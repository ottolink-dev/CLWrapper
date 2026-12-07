/* Copyright (c) 2025 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

/**
 * @file run.hpp
 * @author Otto Link (otto.link.bv@gmail.com)
 * @brief Handles OpenCL kernel execution, argument bindings, and memory
 * transfers.
 * @copyright Copyright (c) 2025
 */
#pragma once
#include <map>
#include <string>
#include <vector>

#include <CL/opencl.hpp>

#include "cl_error_lookup.hpp"
#include "cl_wrapper/kernel_manager.hpp"

namespace clwrapper
{

/**
 * @brief Helper utility to calculate the byte size of a standard vector.
 * @tparam T The element type of the vector.
 * @param v The vector reference.
 * @return Total byte size of the vector elements.
 */
template <typename T> size_t vector_sizeof(const typename std::vector<T> &v)
{
  return sizeof(T) * v.size();
}

/**
 * @struct Buffer
 * @brief Wrap container for an OpenCL 1D memory buffer and its host reference.
 */
struct Buffer
{
  cl::Buffer cl_buffer;  ///< The OpenCL buffer object.
  void      *vector_ref; ///< Host pointer reference.
  size_t     size;       ///< Total buffer size in bytes.
};

/**
 * @struct Image2D
 * @brief Wrap container for an OpenCL 2D image and its host reference.
 */
struct Image2D
{
  cl::Image2D cl_image;   ///< The OpenCL 2D image object.
  void       *vector_ref; ///< Host pointer reference.
  int         width;      ///< Width of the 2D image.
  int         height;     ///< Height of the 2D image.
};

/**
 * @enum Direction
 * @brief Declares the data flow direction relative to the host for image
 * bindings.
 */
enum Direction
{
  IN,   ///< Input data flow (read-only on device, initialised from host).
  OUT,  ///< Output data flow (write-only on device).
  INOUT ///< Read-write on device, initialised from host; may feed another
        ///< kernel or be rebound with set_argument (ping-pong buffers).
};

/**
 * @class Run
 * @brief Handles single execution instances of a specific OpenCL kernel.
 *
 * Manages binding simple arguments, 1D buffers, and 2D images, triggering
 * NDRange kernel execution, and transferring data between device and host
 * memory.
 */
class Run
{
public:
  /**
   * @brief Constructs a Run instance for a specific kernel.
   * @param kernel_name The name of the kernel to bind and run.
   */
  Run(const std::string &kernel_name);

  /**
   * @brief Constructs a Run that enqueues on an existing command queue.
   * Several Runs sharing one in-order queue execute in submission order
   * without host synchronisation, which lets a multi-kernel loop keep its
   * data on the device (see execute_async / finish).
   * @param kernel_name The name of the kernel to bind and run.
   * @param queue       Queue to share, typically another Run's get_queue().
   */
  Run(const std::string &kernel_name, const cl::CommandQueue &queue);

  /**
   * @brief Destructor. Automatically flushes and finishes active command
   * queues.
   */
  ~Run();

  /**
   * @brief Binds a single value argument to the next available kernel argument
   * index.
   * @tparam T The argument type.
   * @param arg The value to bind.
   */
  template <typename T> void bind_arguments(T arg)
  {
    this->err = this->cl_kernel.setArg(this->arg_count++, arg);
    clerror::throw_opencl_error(this->err);
  }

  /**
   * @brief Binds multiple value arguments sequentially.
   * @tparam Args Variadic parameter pack.
   * @param args Arguments to bind.
   */
  template <typename... Args> void bind_arguments(Args... args)
  {
    (this->bind_arguments(args), ...);
  }

  /**
   * @brief Explicitly overrides a specific argument index with a value.
   * @tparam T The argument type.
   * @param arg_pos Zero-indexed argument position.
   * @param arg The value to set.
   */
  template <typename T> void set_argument(int arg_pos, T arg)
  {
    this->err = this->cl_kernel.setArg(arg_pos, arg);
    clerror::throw_opencl_error(this->err);
  }

  /**
   * @brief Binds a mutable host vector as a 1D OpenCL buffer.
   * @tparam T The element type.
   * @param id A unique string ID to identify this buffer.
   * @param vector Ref to the host vector.
   * @param flags OpenCL memory flags (e.g. CL_MEM_READ_WRITE).
   */
  template <typename T>
  void bind_buffer(const std::string &id,
                   std::vector<T>    &vector,
                   cl_mem_flags       flags = CL_MEM_READ_WRITE)
  {
    Buffer buffer;
    buffer.vector_ref = static_cast<void *>(vector.data());
    buffer.size = vector_sizeof<T>(vector);
    buffer.cl_buffer = cl::Buffer(KernelManager::context(),
                                  flags,
                                  buffer.size,
                                  nullptr,
                                  &this->err);
    clerror::throw_opencl_error(this->err);

    this->err = this->cl_kernel.setArg(this->arg_count++, buffer.cl_buffer);
    clerror::throw_opencl_error(this->err);

    this->buffers[id] = buffer;
  }

  /**
   * @brief Binds a const host vector as a 1D OpenCL buffer (backward
   * compatibility overload).
   * @tparam T The element type.
   * @param id A unique string ID.
   * @param vector Ref to the const host vector.
   * @param flags OpenCL memory flags.
   */
  template <typename T>
  void bind_buffer(const std::string    &id,
                   const std::vector<T> &vector,
                   cl_mem_flags          flags = CL_MEM_READ_WRITE)
  {
    this->bind_buffer<T>(id, const_cast<std::vector<T> &>(vector), flags);
  }

  /**
   * @brief Binds a device buffer created by another Run (or earlier by this
   * one) to the next kernel argument and registers it under `id`, so
   * read_buffer / write_buffer work from this Run too. No device memory is
   * allocated and no data is transferred.
   * @param id     A unique string ID for this Run.
   * @param buffer Buffer descriptor obtained from get_buffer().
   */
  void bind_buffer(const std::string &id, const Buffer &buffer)
  {
    this->err = this->cl_kernel.setArg(this->arg_count++, buffer.cl_buffer);
    clerror::throw_opencl_error(this->err);

    this->buffers[id] = buffer;
  }

  /**
   * @brief Returns the descriptor of a bound 1D buffer so it can be shared
   * with another Run (bind_buffer) or rebound to a different argument position
   * with set_argument(pos, buffer.cl_buffer).
   * @param id The unique string ID of the buffer.
   * @return The buffer descriptor; empty (null cl_buffer) if the id is unknown.
   */
  Buffer get_buffer(const std::string &id) const
  {
    auto it = this->buffers.find(id);
    if (it == this->buffers.end())
    {
      return Buffer();
    }
    return it->second;
  }

  /**
   * @brief Binds a host vector as a 2D float image with a specified direction.
   */
  void bind_imagef(const std::string  &id,
                   std::vector<float> &vector,
                   int                 width,
                   int                 height,
                   Direction           direction);

  /**
   * @brief Binds a host vector as a 2D float image (backward compatibility
   * overload).
   */
  void bind_imagef(const std::string  &id,
                   std::vector<float> &vector,
                   int                 width,
                   int                 height,
                   bool                is_out = false);

  /**
   * @brief Binds a const host vector as a 2D float image (backward
   * compatibility overload).
   */
  void bind_imagef(const std::string        &id,
                   const std::vector<float> &vector,
                   int                       width,
                   int                       height,
                   bool                      is_out = false);

  /**
   * @brief Binds a device image created by another Run (or earlier by this
   * one) to the next kernel argument and registers it under `id`, so
   * read_imagef / write_imagef work from this Run too. No device memory is
   * allocated and no data is transferred.
   * @param id    A unique string ID for this Run.
   * @param image Image descriptor obtained from get_image2d().
   */
  void bind_image2d(const std::string &id, const Image2D &image);

  /**
   * @brief Returns the descriptor of a bound 2D image so it can be shared
   * with another Run (bind_image2d) or rebound to a different argument
   * position with set_argument(pos, image.cl_image).
   * @param id The unique string ID of the image.
   * @return The image descriptor; empty (null cl_image) if the id is unknown.
   */
  Image2D get_image2d(const std::string &id) const;

  /**
   * @brief Executes the kernel over a 1D range.
   * @param total_elements The total size of work-items.
   * @param p_elapsed_time Optional out parameter to receive execution duration
   * in milliseconds.
   */
  void execute(int total_elements, float *p_elapsed_time = nullptr);

  /**
   * @brief Executes the kernel over a 2D range.
   * @param global_range_2d The 2D dimensions of work-items (width, height).
   * @param p_elapsed_time Optional out parameter to receive execution duration
   * in milliseconds.
   */
  void execute(const std::vector<int> &global_range_2d,
               float                  *p_elapsed_time = nullptr);

  /**
   * @brief Enqueues the kernel over a 1D range and returns immediately. Call
   * finish() before reading results back.
   * @param total_elements The total size of work-items.
   */
  void execute_async(int total_elements);

  /**
   * @brief Enqueues the kernel over a 2D range and returns immediately. Call
   * finish() before reading results back.
   * @param global_range_2d The 2D dimensions of work-items (width, height).
   */
  void execute_async(const std::vector<int> &global_range_2d);

  /**
   * @brief Executes the kernel over a 2D range cut in work-groups of a given
   * size, as needed by a kernel declared with reqd_work_group_size (whose
   * work-groups share local memory). The range is rounded up to a multiple of
   * the work-group size: the kernel must ignore the work-items outside.
   * @param global_range_2d The 2D dimensions of work-items (width, height).
   * @param local_range_2d The 2D dimensions of a work-group.
   */
  void execute(const std::vector<int> &global_range_2d,
               const std::vector<int> &local_range_2d);

  /**
   * @brief Same as execute(global_range_2d, local_range_2d), but returns once
   * the kernel is enqueued. Call finish() before reading results back.
   * @param global_range_2d The 2D dimensions of work-items (width, height).
   * @param local_range_2d The 2D dimensions of a work-group.
   */
  void execute_async(const std::vector<int> &global_range_2d,
                     const std::vector<int> &local_range_2d);

  /**
   * @brief Blocks until every command enqueued on this Run's queue completed.
   */
  void finish();

  /**
   * @brief Access the command queue used by this Run, to share it with
   * another Run.
   * @return The queue.
   */
  cl::CommandQueue get_queue() const;

  /**
   * @brief Reads data back from the specified device buffer to its registered
   * host vector.
   * @param id The unique string ID of the buffer.
   */
  void read_buffer(const std::string &id);

  /**
   * @brief Reads data back from the specified 2D device image to its registered
   * host vector.
   * @param id The unique string ID of the image.
   */
  void read_imagef(const std::string &id);

  /**
   * @brief Resets the internal bound arguments counter back to zero.
   */
  void reset_argcount();

  /**
   * @brief Writes data from the registered host vector to the specified device
   * buffer.
   * @param id The unique string ID of the buffer.
   */
  void write_buffer(const std::string &id);

  /**
   * @brief Writes data from the registered host vector to the specified 2D
   * device image.
   * @param id The unique string ID of the image.
   */
  void write_imagef(const std::string &id);

  /**
   * @brief Copies the content of the 2D device image src_id into the 2D
   * device image dst_id (same size) on the device, without going through the
   * host: same content as read_imagef(src_id) then write_imagef(dst_id) when
   * both share the host vector, for a fraction of the time.
   * @param src_id The unique string ID of the source image.
   * @param dst_id The unique string ID of the destination image.
   */
  void copy_imagef(const std::string &src_id, const std::string &dst_id);

private:
  std::string kernel_name;

  cl::CommandQueue queue;

  cl::Kernel cl_kernel;

  int arg_count = 0;

  std::map<std::string, Buffer> buffers;

  std::map<std::string, Image2D> images_2d;

  int err = 0;
};

} // namespace clwrapper
