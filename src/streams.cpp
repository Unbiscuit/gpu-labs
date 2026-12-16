#include "bench.hpp"
constexpr int block=512;
static int blocks(int n) {return (n+block-1)/block;}

// All cross-block sums stay on the device. The host only schedules levels.
struct Levels {
    std::vector<Buffer> sums, scanned;
    Levels(GPU& gpu,int n) {
        do {
            n=blocks(n);
            sums.push_back(gpu.buffer(size_t(n)*4));
            scanned.push_back(gpu.buffer(size_t(n)*4));
        } while(n>1);
    }
    void scan(GPU& gpu,const Buffer& in,const Buffer& out,int n,bool indices,int level=0) {
        int groups=blocks(n);
        gpu.run(indices?"scan_uint":"scan_float",size_t(groups)*256,256,in,out,sums[level],n);
        if(groups>1) {
            scan(gpu,sums[level],scanned[level],groups,indices,level+1);
            gpu.run(indices?"add_uint":"add_float",n,256,out,scanned[level],n);
        }
    }
    const Buffer& reduce(GPU& gpu,const Buffer& in,int n) {
        const Buffer* src=&in;
        for(auto& dest:sums) {
            int groups=blocks(n);
            gpu.run("block_reduce",size_t(groups)*256,256,*src,dest,n);
            src=&dest; n=groups;
        }
        return *src;
    }
};

// Two-pass OpenMP reference: prefix offsets of contiguous thread ranges.
static int prefix_cpu(const float* in,float* out,int n,bool filter) {
    std::vector<double> offsets(omp_get_max_threads()+1);
    int count=n;
    #pragma omp parallel
    {
        int t=omp_get_thread_num(), threads=omp_get_num_threads();
        int first=(int64_t(n)*t)/threads, last=(int64_t(n)*(t+1))/threads;
        float sum=0;
        for(int i=first;i<last;++i) {
            if(filter) sum+=in[i]>0;
            else {sum+=in[i]; out[i]=sum;}
        }
        offsets[t+1]=sum;
        #pragma omp barrier
        #pragma omp single
        {
            for(int j=1;j<=threads;++j) offsets[j]+=offsets[j-1];
            if(filter) count=int(offsets[threads]);
        }
        if(filter) {
            int j=int(offsets[t]);
            for(int i=first;i<last;++i) if(in[i]>0) out[j++]=in[i];
        } else {
            float carry=float(offsets[t]);
            #pragma omp simd
            for(int i=first;i<last;++i) out[i]+=carry;
        }
    }
    return count;
}

static void benchmark(GPU& gpu,Results& result,const std::string& op,int n) {
    bool filter=op=="filter",reduce=op=="reduce";
    InputArray a(gpu,n);
    HostArray<float> answer(gpu,reduce?1:n);
    std::vector<float> host_input(n);
    std::vector<float> expected(answer.size);
    std::mt19937 rng(812);
    for(auto& value:host_input) value=(int(rng()%33)-16)/16.f;
    a.prepare(host_input);
    auto output=gpu.buffer(answer.bytes());
    auto flags=gpu.buffer(filter?a.bytes:4), offsets=gpu.buffer(filter?a.bytes:4);
    Levels levels(gpu,n);
    for(int rep=0;rep<=5;++rep) {
        auto t=Clock::now(); int count=1;
        if(reduce) {
            float sum=0;
            #pragma omp parallel for simd reduction(+:sum)
            for(int i=0;i<n;++i) sum+=host_input[i];
            expected[0]=sum;
        } else count=prefix_cpu(host_input.data(),expected.data(),n,filter);
        double cpu=ms(t); t=Clock::now();
        const Buffer& input=a.send();
        cl_uint actual=filter?0:count;
        if(reduce) gpu.read(levels.reduce(gpu,input,n),answer.data,sizeof(float));
        else if(filter) {
            gpu.run("mark_positive",n,256,input,flags,n);
            levels.scan(gpu,flags,offsets,n,true);
            gpu.run("scatter_positive",n,256,input,offsets,output,n);
            gpu.read(offsets,&actual,sizeof(actual),size_t(n-1)*sizeof(actual));
            require(actual<=cl_uint(n),"Invalid filter size");
            gpu.read(output,answer.data,actual*sizeof(float));
        } else {
            levels.scan(gpu,input,output,n,false);
            gpu.read(output,answer.data,answer.bytes());
        }
        a.return_to_host();
        double total=ms(t); auto phases=gpu.profile();
        require(int(actual)==count,"Different output length");
        auto err=max_error(expected.data(),answer.data,count);
        require(err==0,op+" mismatch");
        result.row(op,std::to_string(n),rep,cpu,total,phases,err,count);
    }
}
void streams(GPU& gpu,Results& result) {
    benchmark(gpu,result,"reduce",10*1024*1024);
    benchmark(gpu,result,"scan",10*1024*1024);
    benchmark(gpu,result,"filter",1024*1024);
}
