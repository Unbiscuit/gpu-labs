#pragma once
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using Clock=std::chrono::steady_clock;
inline double ms(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
inline void check(cl_int code, const char *op) {
    if (code!=CL_SUCCESS) throw std::runtime_error(std::string(op)+" (OpenCL "+std::to_string(code)+")");
}
template<class T, auto release> class Handle {
    T id{};
public:
    Handle()=default;
    explicit Handle(T p):id(p) {}
    Handle(Handle&& other) noexcept : id(std::exchange(other.id,nullptr)) {}
    Handle& operator=(Handle&& other) noexcept { std::swap(id,other.id); return *this; }
    Handle(const Handle&)=delete;
    ~Handle() { if(id) release(id); }
    operator T() const { return id; }
};
using Buffer=Handle<cl_mem,clReleaseMemObject>;
using Event=Handle<cl_event,clReleaseEvent>;
enum Phase { Input, Compute, Output };

inline std::string device_string(cl_device_id device, cl_device_info field) {
    size_t size=0;
    check(clGetDeviceInfo(device,field,0,nullptr,&size),"device info size");
    std::string value(size,'\0');
    check(clGetDeviceInfo(device,field,size,value.data(),nullptr),"device info");
    if (!value.empty() && value.back()=='\0') value.pop_back();
    return value;
}
inline size_t rounded(size_t n, size_t group) { return (n+group-1)/group*group; }

class GPU {
    Handle<cl_context,clReleaseContext> ctx;
    Handle<cl_command_queue,clReleaseCommandQueue> queue;
    Handle<cl_program,clReleaseProgram> program;
    std::map<std::string,Handle<cl_kernel,clReleaseKernel>> kernels;
    std::vector<std::pair<Phase,Event>> events;
    static void arg(cl_kernel k, int i, const Buffer& buffer) {
        cl_mem mem=buffer; check(clSetKernelArg(k,i,sizeof(mem),&mem),"buffer argument");
    }
    static void arg(cl_kernel k, int i, int value) {
        check(clSetKernelArg(k,i,sizeof(value),&value),"integer argument");
    }
public:
    std::string name,driver;
    cl_bool unified=CL_FALSE;
    explicit GPU(const std::filesystem::path& folder) {
        cl_uint count=0;
        check(clGetPlatformIDs(0,nullptr,&count),"platform count");
        std::vector<cl_platform_id> platforms(count);
        check(clGetPlatformIDs(count,platforms.data(),nullptr),"platform list");
        cl_device_id selected=nullptr;
        cl_ulong largest=0;
        for(auto platform:platforms) {
            cl_uint n=0;
            cl_int status=clGetDeviceIDs(platform,CL_DEVICE_TYPE_GPU,0,nullptr,&n);
            if(status==CL_DEVICE_NOT_FOUND) continue;
            check(status,"device count");
            std::vector<cl_device_id> ids(n);
            check(clGetDeviceIDs(platform,CL_DEVICE_TYPE_GPU,n,ids.data(),nullptr),"device list");
            for(auto device:ids) {
                cl_ulong memory=0; cl_bool unified=0;
                check(clGetDeviceInfo(device,CL_DEVICE_GLOBAL_MEM_SIZE,sizeof(memory),&memory,nullptr),"memory");
                check(clGetDeviceInfo(device,CL_DEVICE_HOST_UNIFIED_MEMORY,sizeof(unified),&unified,nullptr),"memory type");
                // Prefer a discrete device, then the largest memory size.
                cl_ulong score=memory+(unified?0:(cl_ulong(1)<<60));
                if(!selected || score>largest) { selected=device; largest=score; }
            }
        }
        if(!selected) throw std::runtime_error("No OpenCL GPU available");
        name=device_string(selected,CL_DEVICE_NAME); driver=device_string(selected,CL_DRIVER_VERSION);
        check(clGetDeviceInfo(selected,CL_DEVICE_HOST_UNIFIED_MEMORY,sizeof(unified),&unified,nullptr),"unified memory");
        cl_int e=0;
        ctx=decltype(ctx)(clCreateContext(nullptr,1,&selected,nullptr,nullptr,&e)); check(e,"context");
        queue=decltype(queue)(clCreateCommandQueue(ctx,selected,CL_QUEUE_PROFILING_ENABLE,&e)); check(e,"queue");
        std::string source;
        for(auto file:{"algebra.cl","scan.cl","physics.h","simulation.cl"}) {
            std::ifstream in(folder/file);
            if(!in) throw std::runtime_error(std::string("Missing kernel file ")+file);
            std::ostringstream stream; stream<<in.rdbuf(); source+=stream.str()+"\n";
        }
        const char *ptr=source.c_str();
        program=decltype(program)(clCreateProgramWithSource(ctx,1,&ptr,nullptr,&e)); check(e,"program");
        cl_device_fp_config fp=0;
        check(clGetDeviceInfo(selected,CL_DEVICE_SINGLE_FP_CONFIG,sizeof(fp),&fp,nullptr),"float capabilities");
        std::string options="-cl-std=CL1.2";
        if(fp & CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT)
            options+=" -cl-fp32-correctly-rounded-divide-sqrt";
        e=clBuildProgram(program,1,&selected,options.c_str(),nullptr,nullptr);
        if(e) {
            size_t n=0; clGetProgramBuildInfo(program,selected,CL_PROGRAM_BUILD_LOG,0,nullptr,&n);
            std::string log(n,'\0'); clGetProgramBuildInfo(program,selected,CL_PROGRAM_BUILD_LOG,n,log.data(),nullptr);
            throw std::runtime_error("OpenCL build: "+log);
        }
    }
    Buffer buffer(size_t bytes, cl_mem_flags flags=CL_MEM_READ_WRITE) {
        cl_int e; Buffer b(clCreateBuffer(ctx,flags,std::max<size_t>(bytes,4),nullptr,&e));
        check(e,"allocate"); return b;
    }
    void* map(const Buffer& buf,size_t bytes) {
        cl_int e; auto p=clEnqueueMapBuffer(queue,buf,CL_TRUE,CL_MAP_READ|CL_MAP_WRITE,0,bytes,0,nullptr,nullptr,&e);
        check(e,"map host memory"); return p;
    }
    void unmap(const Buffer& buf,void* ptr) {
        check(clEnqueueUnmapMemObject(queue,buf,ptr,0,nullptr,nullptr),"unmap"); finish();
    }
    void publish(const Buffer& buf,void* ptr) {
        cl_event event;
        check(clEnqueueUnmapMemObject(queue,buf,ptr,0,nullptr,&event),"publish host input");
        events.emplace_back(Input,Event(event));
    }
    void write(const Buffer& dest,const void* src,size_t bytes) {
        if(!bytes) return;
        cl_event event;
        check(clEnqueueWriteBuffer(queue,dest,CL_FALSE,0,bytes,src,0,nullptr,&event),"write");
        events.emplace_back(Input,Event(event));
    }
    void read(const Buffer& src,void* dest,size_t bytes,size_t offset=0) {
        if(!bytes) return;
        cl_event event;
        check(clEnqueueReadBuffer(queue,src,CL_TRUE,offset,bytes,dest,0,nullptr,&event),"read");
        events.emplace_back(Output,Event(event));
    }
    template<class... Args>
    void launch(const char* name,int dims,const size_t* global,const size_t* local,const Args&... args) {
        auto& handle=kernels[name];
        if(!handle) { cl_int e; handle=decltype(kernels)::mapped_type(clCreateKernel(program,name,&e)); check(e,name); }
        cl_kernel k=handle; int i=0; (arg(k,i++,args),...);
        cl_event event;
        check(clEnqueueNDRangeKernel(queue,k,dims,nullptr,global,local,0,nullptr,&event),name);
        events.emplace_back(Compute,Event(event));
    }
    template<class... Args>
    void run(const char* name,size_t work,size_t group,const Args&... args) {
        size_t global=rounded(work,group);
        launch(name,1,&global,&group,args...);
    }
    void finish() { check(clFinish(queue),"finish"); }
    std::array<double,3> profile() {
        std::array<double,3> sums{};
        for(auto& entry:events) {
            cl_ulong a=0,b=0;
            check(clGetEventProfilingInfo(entry.second,CL_PROFILING_COMMAND_START,sizeof(a),&a,nullptr),"event start");
            check(clGetEventProfilingInfo(entry.second,CL_PROFILING_COMMAND_END,sizeof(b),&b,nullptr),"event end");
            sums[entry.first]+=(b-a)*1e-6;
        }
        events.clear();
        return sums;
    }
};

// On an integrated GPU, the mapped input and kernel buffer are the same
// allocation. Map/unmap explicitly transfers ownership between host and GPU.
struct InputArray {
    GPU& gpu;
    size_t bytes;
    Buffer staging, device;
    float* ptr=nullptr;
    InputArray(GPU& g,size_t n):gpu(g),bytes(n*sizeof(float)),
        staging(g.buffer(bytes,CL_MEM_READ_WRITE|CL_MEM_ALLOC_HOST_PTR)) {
        if(!gpu.unified) device=gpu.buffer(bytes);
    }
    void prepare(const std::vector<float>& values) {
        if(!ptr) ptr=static_cast<float*>(gpu.map(staging,bytes));
        std::copy(values.begin(),values.end(),ptr);
    }
    const Buffer& send() {
        if(gpu.unified) {
            gpu.publish(staging,ptr);
            ptr=nullptr;
            return staging;
        }
        gpu.write(device,ptr,bytes);
        return device;
    }
    void return_to_host() {
        if(gpu.unified) ptr=static_cast<float*>(gpu.map(staging,bytes));
    }
    ~InputArray() {if(ptr) gpu.unmap(staging,ptr);}
};

// The mapped allocation provides page-locked staging for explicit DMA transfers.
template<class T> struct HostArray {
    GPU& gpu;
    Buffer backing;
    T* data;
    size_t size;
    HostArray(GPU& g,size_t n):gpu(g),backing(g.buffer(n*sizeof(T),CL_MEM_READ_WRITE|CL_MEM_ALLOC_HOST_PTR)),
        data(static_cast<T*>(g.map(backing,std::max<size_t>(n*sizeof(T),4)))),size(n) {}
    HostArray(const HostArray&)=delete;
    ~HostArray() { gpu.unmap(backing,data); }
    T& operator[](size_t i) {return data[i];}
    size_t bytes() const {return size*sizeof(T);}
};
