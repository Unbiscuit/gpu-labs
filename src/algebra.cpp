#include "bench.hpp"

static void product(GPU& gpu, Results& results,int m,int k,int n) {
    const bool matrix=n>1;
    int na=m*k, nb=k*n, nc=m*n;
    InputArray a(gpu,na), b(gpu,nb);
    HostArray<float> out(gpu,nc);
    std::vector<float> expected(nc);
    std::mt19937 rng(413);
    // Binary fractions exercise signs and fractional inputs with a reproducible reference.
    auto value=[&](){return (int(rng()%33)-16)/16.f;};
    // Ordinary cached host memory for the CPU, pinned staging for the GPU.
    std::vector<float> left(na),right(nb);
    std::generate(left.begin(),left.end(),value); std::generate(right.begin(),right.end(),value);
    a.prepare(left); b.prepare(right);
    auto dc=gpu.buffer(out.bytes());
    std::string op_name=matrix?"matrix-matrix":"matrix-vector";
    std::string shape=std::to_string(m)+"x"+std::to_string(k);
    if(matrix) shape+="x"+std::to_string(n);
    for(int rep=0;rep<=5;++rep) {
        auto t=Clock::now();
        if(matrix) {
            // Contiguous SIMD updates across each row of C.
            #pragma omp parallel for
            for(int i=0;i<m;++i) {
                float *row=expected.data()+i*n;
                std::fill_n(row,n,0.f);
                for(int q=0;q<k;++q) {
                    float x=left[i*k+q];
                    #pragma omp simd
                    for(int j=0;j<n;++j) row[j]+=x*right[q*n+j];
                }
            }
        } else {
            #pragma omp parallel for
            for(int i=0;i<m;++i) {
                float sum=0;
                #pragma omp simd reduction(+:sum)
                for(int j=0;j<k;++j) sum+=left[i*k+j]*right[j];
                expected[i]=sum;
            }
        }
        double cpu=ms(t); t=Clock::now();
        const Buffer& da=a.send();
        const Buffer& db=b.send();
        if(matrix) {
            size_t global[]={rounded(n,16),rounded(m,16)}, local[]={16,16};
            gpu.launch("matrix_matrix",2,global,local,da,db,dc,m,k,n);
        } else gpu.run("matrix_vector",size_t(m)*256,256,da,db,dc,k);
        gpu.read(dc,out.data,out.bytes());
        a.return_to_host(); b.return_to_host();
        double total=ms(t); auto phases=gpu.profile();
        double err=max_error(expected.data(),out.data,nc);
        require(err==0,op_name+" mismatch");
        results.row(op_name,shape,rep,cpu,total,phases,err,nc);
    }
}
void algebra(GPU& gpu,Results& result) {
    product(gpu,result,10240,10240,1);
    product(gpu,result,1024,1024,1024);
}
