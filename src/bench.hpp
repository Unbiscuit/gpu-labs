#pragma once
#include "opencl.hpp"
#include <omp.h>
#include <cmath>
#include <iomanip>
#include <random>

struct Results {
    std::filesystem::path dir;
    std::ofstream csv;
    explicit Results(std::filesystem::path path):dir(std::move(path)) {
        std::filesystem::create_directories(dir);
        csv.open(dir/"timings.csv");
        csv.exceptions(std::ios::badbit|std::ios::failbit);
        csv<<"operation,size,repeat,openmp_ms,opencl_total_ms,copy_in_ms,kernel_ms,copy_out_ms,error,count\n";
        csv<<std::fixed<<std::setprecision(7);
    }
    void row(const std::string& op,const std::string& size,int rep,double cpu,double total,
             std::array<double,3> phases,double error,int count) {
        if(rep==0) return; // warm-up
        csv<<op<<','<<size<<','<<rep<<','<<cpu<<','<<total<<','<<phases[0]<<','<<phases[1]<<','
           <<phases[2]<<','<<error<<','<<count<<std::endl;
        if(rep==1) std::cout<<op<<" "<<size<<" verified; CPU "<<cpu<<" ms, GPU "<<total<<" ms\n"<<std::flush;
    }
};
inline void require(bool ok,const std::string& message) {
    if(!ok) throw std::runtime_error(message);
}
inline double max_error(const float *a,const float *b,int n) {
    double error=0;
    for(int i=0;i<n;++i) {
        if(!std::isfinite(a[i]) || !std::isfinite(b[i])) throw std::runtime_error("Non-finite result");
        error=std::max(error,std::abs(double(a[i])-b[i]));
    }
    return error;
}
void algebra(GPU&,Results&);
void streams(GPU&,Results&);
void rays(GPU&,Results&);
void fluid(GPU&,Results&);
