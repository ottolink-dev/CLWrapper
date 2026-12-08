/* Copyright (c) 2025 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <stdexcept>

#include <omp.h>

#include "cl_error_lookup.hpp"

#include "cl_wrapper/device_manager.hpp"
#include "cl_wrapper/kernel_manager.hpp"
#include "cl_wrapper/logger.hpp"
#include "cl_wrapper/run.hpp"

namespace clwrapper
{

namespace
{

// --- Transfers through pinned memory
//
// The driver copies a pageable host vector through small staging buffers of
// its own: an upload of 2048 x 2048 floats took 2.3-4.4 ms when an image was
// created from it (CL_MEM_COPY_HOST_PTR) and 1.5 ms with a write, a download
// 1.5-3.5 ms. From pinned (page-locked) memory the same transfers take
// 0.35-0.76 ms, and the copy between the vector and the pinned buffer, spread
// over threads, about 0.3-0.5 ms. Large transfers therefore go through a
// pinned buffer, mapped once and reused.
//
// Transfers of 1 MB and more use it. The buffer serves one transfer at a time:
// a transfer which finds it in use (the tile workers call the GPU at the same
// time) goes directly from / to the vector, as before.

// transfers below this size go directly from / to the vector
constexpr size_t pinned_min_bytes = size_t(1) << 20;

class PinnedBuffer
{
public:
  static PinnedBuffer &get()
  {
    // never destroyed: the OpenCL context may be gone at exit
    static PinnedBuffer *buffer = new PinnedBuffer();
    return *buffer;
  }

  // the mapped buffer, of at least `bytes` bytes, or nullptr when it is in use
  // or cannot be had; to be given back with release() when not nullptr
  void *acquire(cl::CommandQueue &queue, size_t bytes)
  {
    bool expected = false;
    if (!this->busy.compare_exchange_strong(expected, true)) return nullptr;

    // the buffer belongs to one context: a program rebuild or a device switch
    // creates a new one, the buffer is then made again in the new context
    const cl::Context context = queue.getInfo<CL_QUEUE_CONTEXT>();
    if (this->ptr && this->map_queue.getInfo<CL_QUEUE_CONTEXT>()() != context())
      this->drop();

    if (bytes > this->size)
    {
      this->drop();

      // rounded up to a whole MB
      const size_t new_size = (bytes + (size_t(1) << 20) - 1) &
                              ~((size_t(1) << 20) - 1);
      cl_int     err = CL_SUCCESS;
      cl::Buffer b(context,
                   CL_MEM_ALLOC_HOST_PTR | CL_MEM_READ_WRITE,
                   new_size,
                   nullptr,
                   &err);
      void      *p = nullptr;
      if (err == CL_SUCCESS)
        p = queue.enqueueMapBuffer(b,
                                   CL_TRUE,
                                   CL_MAP_READ | CL_MAP_WRITE,
                                   0,
                                   new_size,
                                   nullptr,
                                   nullptr,
                                   &err);
      if (err != CL_SUCCESS || !p)
      {
        this->busy.store(false);
        return nullptr;
      }

      this->buffer = b;
      this->map_queue = queue;
      this->ptr = p;
      this->size = new_size;
    }

    return this->ptr;
  }

  void release()
  {
    this->busy.store(false);
  }

private:
  // unmaps on the queue it was mapped with, which keeps its context alive
  void drop()
  {
    if (this->ptr)
    {
      this->map_queue.enqueueUnmapMemObject(this->buffer, this->ptr);
      this->map_queue.finish();
    }
    this->buffer = cl::Buffer();
    this->map_queue = cl::CommandQueue();
    this->ptr = nullptr;
    this->size = 0;
  }

  std::atomic<bool> busy{false};
  cl::Buffer        buffer;
  cl::CommandQueue  map_queue;
  void             *ptr = nullptr;
  size_t            size = 0;
};

// memcpy spread over a few threads when it is large
void copy_bytes(void *dst, const void *src, size_t size)
{
  if (size < (size_t(2) << 20) || omp_in_parallel())
  {
    std::memcpy(dst, src, size);
    return;
  }

  constexpr int nchunks = 8;
#pragma omp parallel for num_threads(nchunks) schedule(static)
  for (int c = 0; c < nchunks; ++c)
  {
    const size_t a = (size * c / nchunks) & ~size_t(63);
    const size_t b = c == nchunks - 1
                         ? size
                         : (size * (c + 1) / nchunks) & ~size_t(63);
    std::memcpy(static_cast<char *>(dst) + a,
                static_cast<const char *>(src) + a,
                b - a);
  }
}

void *acquire_pinned(cl::CommandQueue &queue, size_t size)
{
  return size >= pinned_min_bytes ? PinnedBuffer::get().acquire(queue, size)
                                  : nullptr;
}

cl_int upload_image(cl::CommandQueue  &queue,
                    const cl::Image2D &image,
                    int                width,
                    int                height,
                    const void        *host)
{
  const cl::array<size_t, 3> origin = {0, 0, 0};
  const cl::array<size_t, 3> region = {(size_t)width, (size_t)height, 1};
  const size_t               size = (size_t)width * height * sizeof(float);

  void *pinned = acquire_pinned(queue, size);
  if (!pinned)
    return queue.enqueueWriteImage(image, CL_TRUE, origin, region, 0, 0, host);

  copy_bytes(pinned, host, size);
  const cl_int err =
      queue.enqueueWriteImage(image, CL_TRUE, origin, region, 0, 0, pinned);
  PinnedBuffer::get().release();
  return err;
}

cl_int download_image(cl::CommandQueue  &queue,
                      const cl::Image2D &image,
                      int                width,
                      int                height,
                      void              *host)
{
  const cl::array<size_t, 3> origin = {0, 0, 0};
  const cl::array<size_t, 3> region = {(size_t)width, (size_t)height, 1};
  const size_t               size = (size_t)width * height * sizeof(float);

  void *pinned = acquire_pinned(queue, size);
  if (!pinned)
    return queue.enqueueReadImage(image, CL_TRUE, origin, region, 0, 0, host);

  const cl_int err =
      queue.enqueueReadImage(image, CL_TRUE, origin, region, 0, 0, pinned);
  if (err == CL_SUCCESS) copy_bytes(host, pinned, size);
  PinnedBuffer::get().release();
  return err;
}

cl_int upload_buffer(cl::CommandQueue &queue,
                     const cl::Buffer &buffer,
                     size_t            size,
                     const void       *host)
{
  void *pinned = acquire_pinned(queue, size);
  if (!pinned) return queue.enqueueWriteBuffer(buffer, CL_TRUE, 0, size, host);

  copy_bytes(pinned, host, size);
  const cl_int err = queue.enqueueWriteBuffer(buffer, CL_TRUE, 0, size, pinned);
  PinnedBuffer::get().release();
  return err;
}

cl_int download_buffer(cl::CommandQueue &queue,
                       const cl::Buffer &buffer,
                       size_t            size,
                       void             *host)
{
  void *pinned = acquire_pinned(queue, size);
  if (!pinned) return queue.enqueueReadBuffer(buffer, CL_TRUE, 0, size, host);

  const cl_int err = queue.enqueueReadBuffer(buffer, CL_TRUE, 0, size, pinned);
  if (err == CL_SUCCESS) copy_bytes(host, pinned, size);
  PinnedBuffer::get().release();
  return err;
}

// global range rounded up to a multiple of the work-group size
cl::NDRange checked_global_range(const std::vector<int> &global_range_2d,
                                 const std::vector<int> &local_range_2d)
{
  if (global_range_2d.size() < 2 || local_range_2d.size() < 2 ||
      local_range_2d[0] <= 0 || local_range_2d[1] <= 0)
    throw std::invalid_argument(
        "execute: 2D global and local ranges expected, local sizes > 0");

  const int lx = local_range_2d[0];
  const int ly = local_range_2d[1];
  return cl::NDRange(((global_range_2d[0] + lx - 1) / lx) * lx,
                     ((global_range_2d[1] + ly - 1) / ly) * ly);
}

} // namespace

Run::Run(const std::string &kernel_name) : kernel_name(kernel_name)
{
  Logger::log()->trace("Run::Run [{}]", this->kernel_name.c_str());

  this->queue = cl::CommandQueue(KernelManager::context(),
                                 DeviceManager::device());

  this->cl_kernel = cl::Kernel(KernelManager::program(),
                               this->kernel_name.c_str(),
                               &this->err);
  clerror::throw_opencl_error(this->err);
}

Run::Run(const std::string &kernel_name, const cl::CommandQueue &queue)
    : kernel_name(kernel_name), queue(queue)
{
  Logger::log()->trace("Run::Run [{}] (shared queue)",
                       this->kernel_name.c_str());

  this->cl_kernel = cl::Kernel(KernelManager::program(),
                               this->kernel_name.c_str(),
                               &this->err);
  clerror::throw_opencl_error(this->err);
}

Run::~Run()
{

  this->queue.finish();
}

void Run::bind_imagef(const std::string  &id,
                      std::vector<float> &vector,
                      int                 width,
                      int                 height,
                      Direction           direction)
{

  Image2D img;

  img.vector_ref = static_cast<void *>(vector.data());
  img.width = width;
  img.height = height;

  cl_mem_flags flags = CL_MEM_WRITE_ONLY;
  bool         upload = false;

  switch (direction)
  {
  case Direction::IN:
    flags = CL_MEM_READ_ONLY;
    upload = true;
    break;
  case Direction::OUT: flags = CL_MEM_WRITE_ONLY; break;
  case Direction::INOUT:
    flags = CL_MEM_READ_WRITE;
    upload = true;
    break;
  }

  img.cl_image = cl::Image2D(KernelManager::context(),
                             flags,
                             cl::ImageFormat(CL_R, CL_FLOAT),
                             width,
                             height,
                             0,
                             nullptr,
                             &this->err);
  clerror::throw_opencl_error(this->err);

  // the content written through pinned memory instead of being copied from
  // the vector at creation (CL_MEM_COPY_HOST_PTR)
  if (upload)
  {
    this->err = upload_image(this->queue,
                             img.cl_image,
                             width,
                             height,
                             img.vector_ref);
    clerror::throw_opencl_error(this->err);
  }

  this->err = this->cl_kernel.setArg(this->arg_count++, img.cl_image);
  clerror::throw_opencl_error(this->err);

  this->images_2d[id] = img;
}

void Run::bind_imagef(const std::string  &id,
                      std::vector<float> &vector,
                      int                 width,
                      int                 height,
                      bool                is_out)
{
  Direction direction = is_out ? Direction::OUT : Direction::IN;
  this->bind_imagef(id, vector, width, height, direction);
}

void Run::bind_imagef(const std::string        &id,
                      const std::vector<float> &vector,
                      int                       width,
                      int                       height,
                      bool                      is_out)
{
  this->bind_imagef(id,
                    const_cast<std::vector<float> &>(vector),
                    width,
                    height,
                    is_out);
}

void Run::bind_image2d(const std::string &id, const Image2D &image)
{
  this->err = this->cl_kernel.setArg(this->arg_count++, image.cl_image);
  clerror::throw_opencl_error(this->err);

  this->images_2d[id] = image;
}

Image2D Run::get_image2d(const std::string &id) const
{
  auto it = this->images_2d.find(id);
  if (it == this->images_2d.end())
  {
    Logger::log()->error("unknown 2D imagef id: [{}]", id.c_str());
    return Image2D();
  }
  return it->second;
}

void Run::execute(int total_elements, float *p_elapsed_time)
{

  this->queue.flush();

  int bsize = 8;
  int gsize = ((total_elements + bsize - 1) / bsize) * bsize;

  const cl::NDRange global_work_size(gsize);

  this->err = this->queue.enqueueNDRangeKernel(this->cl_kernel,
                                               cl::NullRange,
                                               global_work_size,
                                               cl::NullRange);
  clerror::throw_opencl_error(this->err);

  auto t0 = std::chrono::high_resolution_clock::now();

  this->err = this->queue.finish();
  clerror::throw_opencl_error(this->err);

  if (p_elapsed_time)
  {
    auto t1 = std::chrono::high_resolution_clock::now();

    *p_elapsed_time =
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count() *
        1e-6f;
  }
}

void Run::execute(const std::vector<int> &global_range_2d,
                  float                  *p_elapsed_time)
{

  this->queue.flush();

  int bsize = 8;
  int gsize_x = ((global_range_2d[0] + bsize - 1) / bsize) * bsize;
  int gsize_y = ((global_range_2d[1] + bsize - 1) / bsize) * bsize;

  const cl::NDRange global_work_size(gsize_x, gsize_y);

  this->err = this->queue.enqueueNDRangeKernel(this->cl_kernel,
                                               cl::NullRange,
                                               global_work_size,
                                               cl::NullRange);
  clerror::throw_opencl_error(this->err);

  auto t0 = std::chrono::high_resolution_clock::now();

  this->err = this->queue.finish();
  clerror::throw_opencl_error(this->err);

  if (p_elapsed_time)
  {
    auto t1 = std::chrono::high_resolution_clock::now();

    *p_elapsed_time =
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count() *
        1e-6f;
  }
}

void Run::execute(const std::vector<int> &global_range_2d,
                  const std::vector<int> &local_range_2d)
{

  this->queue.flush();

  const cl::NDRange global = checked_global_range(global_range_2d,
                                                  local_range_2d);

  this->err = this->queue.enqueueNDRangeKernel(
      this->cl_kernel,
      cl::NullRange,
      global,
      cl::NDRange(local_range_2d[0], local_range_2d[1]));
  clerror::throw_opencl_error(this->err);

  this->err = this->queue.finish();
  clerror::throw_opencl_error(this->err);
}

void Run::execute_async(int total_elements)
{
  int bsize = 8;
  int gsize = ((total_elements + bsize - 1) / bsize) * bsize;

  const cl::NDRange global_work_size(gsize);

  this->err = this->queue.enqueueNDRangeKernel(this->cl_kernel,
                                               cl::NullRange,
                                               global_work_size,
                                               cl::NullRange);
  clerror::throw_opencl_error(this->err);
}

void Run::execute_async(const std::vector<int> &global_range_2d)
{
  int bsize = 8;
  int gsize_x = ((global_range_2d[0] + bsize - 1) / bsize) * bsize;
  int gsize_y = ((global_range_2d[1] + bsize - 1) / bsize) * bsize;

  const cl::NDRange global_work_size(gsize_x, gsize_y);

  this->err = this->queue.enqueueNDRangeKernel(this->cl_kernel,
                                               cl::NullRange,
                                               global_work_size,
                                               cl::NullRange);
  clerror::throw_opencl_error(this->err);
}

void Run::execute_async(const std::vector<int> &global_range_2d,
                        const std::vector<int> &local_range_2d)
{
  const cl::NDRange global = checked_global_range(global_range_2d,
                                                  local_range_2d);

  this->err = this->queue.enqueueNDRangeKernel(
      this->cl_kernel,
      cl::NullRange,
      global,
      cl::NDRange(local_range_2d[0], local_range_2d[1]));
  clerror::throw_opencl_error(this->err);
}

void Run::finish()
{

  this->err = this->queue.finish();
  clerror::throw_opencl_error(this->err);
}

cl::CommandQueue Run::get_queue() const
{
  return this->queue;
}

void Run::read_buffer(const std::string &id)
{

  if (this->buffers.find(id) != this->buffers.end())
  {
    this->err = download_buffer(this->queue,
                                this->buffers[id].cl_buffer,
                                this->buffers[id].size,
                                this->buffers[id].vector_ref);
    clerror::throw_opencl_error(this->err);
  }
  else
  {
    Logger::log()->error("unknown buffer id: [{}]", id.c_str());
  }
}

void Run::read_imagef(const std::string &id)
{

  if (this->images_2d.find(id) != this->images_2d.end())
  {
    this->err = download_image(this->queue,
                               this->images_2d[id].cl_image,
                               this->images_2d[id].width,
                               this->images_2d[id].height,
                               this->images_2d[id].vector_ref);
    clerror::throw_opencl_error(this->err);
  }
  else
  {
    Logger::log()->error("unknown 2D imagef id: [{}]", id.c_str());
  }
}

void Run::reset_argcount()
{
  this->arg_count = 0;
}

void Run::write_buffer(const std::string &id)
{

  if (this->buffers.find(id) != this->buffers.end())
  {
    this->err = upload_buffer(this->queue,
                              this->buffers[id].cl_buffer,
                              this->buffers[id].size,
                              this->buffers[id].vector_ref);
    clerror::throw_opencl_error(this->err);
  }
  else
  {
    Logger::log()->error("unknown buffer id: [{}]", id.c_str());
  }
}

void Run::write_imagef(const std::string &id)
{

  if (this->images_2d.find(id) != this->images_2d.end())
  {
    this->err = upload_image(this->queue,
                             this->images_2d[id].cl_image,
                             this->images_2d[id].width,
                             this->images_2d[id].height,
                             this->images_2d[id].vector_ref);
    clerror::throw_opencl_error(this->err);
  }
  else
  {
    Logger::log()->error("unknown 2D imagef id: [{}]", id.c_str());
  }
}

void Run::copy_imagef(const std::string &src_id, const std::string &dst_id)
{

  const auto src = this->images_2d.find(src_id);
  const auto dst = this->images_2d.find(dst_id);
  if (src == this->images_2d.end() || dst == this->images_2d.end())
  {
    Logger::log()->error("unknown 2D imagef id: [{}] or [{}]",
                         src_id.c_str(),
                         dst_id.c_str());
    return;
  }

  const std::array<cl::size_type, 3> origin = {0, 0, 0};
  const std::array<cl::size_type, 3> region = {
      static_cast<cl::size_type>(src->second.width),
      static_cast<cl::size_type>(src->second.height),
      1};

  // in order with the kernels of the queue: the next kernel sees the copy
  this->err = this->queue.enqueueCopyImage(src->second.cl_image,
                                           dst->second.cl_image,
                                           origin,
                                           origin,
                                           region);
  clerror::throw_opencl_error(this->err);
}

} // namespace clwrapper
