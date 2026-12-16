#include "bench.hpp"
#include "../kernels/physics.h"
#include <cstdint>

using Bytes=std::vector<unsigned char>;
static void ppm(const std::filesystem::path& file,int w,int h,const Bytes& image) {
    std::ofstream stream(file,std::ios::binary);
    stream.exceptions(std::ios::failbit|std::ios::badbit);
    stream<<"P6\n"<<w<<" "<<h<<"\n255\n";
    stream.write(reinterpret_cast<const char*>(image.data()),image.size());
}
static double image_mae(const Bytes& a,const Bytes& b) {
    uint64_t difference=0;
    for(size_t i=0;i<a.size();++i) difference+=std::abs(int(a[i])-int(b[i]));
    return double(difference)/a.size();
}
static Bytes rgb_image(const std::vector<Vec3>& pixels,int w,int h) {
    Bytes out(w*h*3);
    for(int y=0;y<h;++y) for(int x=0;x<w;++x) {
        auto p=pixels[y*w+x];
        float channels[]={p.x,p.y,p.z};
        for(int c=0;c<3;++c) {
            require(std::isfinite(channels[c]),"Non-finite ray color");
            out[((h-1-y)*w+x)*3+c]=int(255.99f*std::clamp(channels[c],0.f,1.f));
        }
    }
    return out;
}
void rays(GPU& gpu,Results& result) {
    static_assert(sizeof(Vec3)==12);
    for(int w:{150,300,600}) {
        const int h=w*2/3, samples=100;
        std::vector<Vec3> cpu(w*h),device(w*h);
        auto pixels=gpu.buffer(device.size()*sizeof(Vec3));
        for(int rep=0;rep<=3;++rep) {
            int frame=0; // same camera, jitter and rays across all timing repetitions
            auto start=Clock::now();
            #pragma omp parallel for schedule(dynamic,1)
            for(int y=0;y<h;++y) for(int x=0;x<w;++x)
                cpu[y*w+x]=ray_pixel(x,y,w,h,samples,frame);
            double cpu_time=ms(start); start=Clock::now();
            gpu.run("ray_tracing_gpu",w*h,128,pixels,w,h,samples,frame);
            gpu.read(pixels,device.data(),device.size()*sizeof(Vec3));
            double total=ms(start); auto phases=gpu.profile();
            auto a=rgb_image(cpu,w,h), b=rgb_image(device,w,h);
            double error=image_mae(a,b);
            require(error<=1.0,"Ray image MAE exceeds one RGB level");
            result.row("ray",std::to_string(w)+"x"+std::to_string(h),rep,cpu_time,total,phases,error,w*h);
            if(rep==1 && w==600) {
                ppm(result.dir/"ray-openmp.ppm",w,h,a);
                ppm(result.dir/"ray-opencl.ppm",w,h,b);
            }
        }
    }
}

static std::vector<Vec2> particles(int n) {
    int cols=std::max(1,int(std::round(std::sqrt(n*17./20.))));
    int rows=(n+cols-1)/cols;
    float pitch=std::min({24.f,400.f/cols,480.f/rows});
    std::vector<Vec2> pos(n); std::mt19937 rng(771);
    auto jitter=[&](){return (int(rng()%2001)-1000)/1000.f;};
    for(int i=0;i<n;++i) pos[i]={200.f+(i/rows)*pitch+jitter(),120.f+(i%rows)*pitch+jitter()};
    return pos;
}
static Bytes fluid_image(const std::vector<Vec2>& pos) {
    Bytes image(800*600*3,233);
    for(auto p:pos) {
        require(std::isfinite(p.x)&&std::isfinite(p.y)&&p.x>=16&&p.x<=784&&p.y>=16&&p.y<=584,
                "Particle outside the container");
        int x=int(std::round(p.x)), y=599-int(std::round(p.y));
        for(int dy=-4;dy<=4;++dy) for(int dx=-4;dx<=4;++dx) if(dx*dx+dy*dy<=16) {
            auto i=((y+dy)*800+x+dx)*3;
            image[i]=51; image[i+1]=153; image[i+2]=255;
        }
    }
    return image;
}
void fluid(GPU& gpu,Results& result) {
    static_assert(sizeof(Vec2)==8);
    std::ofstream quality(result.dir/"sph-quality.csv");
    quality<<"particles,frame,max_position_error_px,position_rmse_px,image_mae_rgb\n";
    for(int n:{340,1024,2048}) {
        auto initial=particles(n); size_t bytes=n*sizeof(Vec2);
        auto dp=gpu.buffer(bytes),dv=gpu.buffer(bytes),df=gpu.buffer(bytes);
        auto dr=gpu.buffer(n*sizeof(float)),dpr=gpu.buffer(n*sizeof(float));
        constexpr int steps=96;
        for(int rep=0;rep<=3;++rep) {
            auto pos=initial;
            std::vector<Vec2> vel(n),force(n),device(n);
            std::vector<float> rho(n),pressure(n);
            gpu.write(dp,initial.data(),bytes); gpu.write(dv,vel.data(),bytes); gpu.finish(); gpu.profile();
            auto start=Clock::now();
            for(int step=0;step<steps;++step) {
                #pragma omp parallel for
                for(int i=0;i<n;++i) density_one(i,n,pos.data(),rho.data(),pressure.data());
                #pragma omp parallel for
                for(int i=0;i<n;++i) force_one(i,n,pos.data(),vel.data(),rho.data(),pressure.data(),force.data());
                #pragma omp parallel for
                for(int i=0;i<n;++i) position_one(i,pos.data(),vel.data(),force.data(),rho.data());
            }
            double cpu_time=ms(start)/steps; start=Clock::now();
            for(int step=0;step<steps;++step) {
                gpu.run("compute_density_and_pressure",n,128,dp,dr,dpr,n);
                gpu.run("compute_forces",n,128,dp,dv,dr,dpr,df,n);
                gpu.run("compute_positions",n,128,dp,dv,df,dr,n);
                gpu.finish();
            }
            double total=ms(start)/steps; auto phases=gpu.profile();
            for(auto& phase:phases) phase/=steps;
            gpu.read(dp,device.data(),bytes); gpu.profile();
            double sum=0,largest=0;
            for(int i=0;i<n;++i) {
                double dx=pos[i].x-device[i].x, dy=pos[i].y-device[i].y;
                double d2=dx*dx+dy*dy; sum+=d2; largest=std::max(largest,std::sqrt(d2));
            }
            double rmse=std::sqrt(sum/n);
            auto a=fluid_image(pos), b=fluid_image(device); double mae=image_mae(a,b);
            require(mae<=4 && rmse<=8,"SPH image or particle error outside tolerance: "+std::to_string(mae)+", "+std::to_string(rmse));
            result.row("sph",std::to_string(n),rep,cpu_time,total,phases,rmse,n);
            if(rep==1) {
                quality<<n<<','<<steps<<','<<largest<<','<<rmse<<','<<mae<<'\n';
                if(n==340) {
                    ppm(result.dir/"sph-openmp.ppm",800,600,a);
                    ppm(result.dir/"sph-opencl.ppm",800,600,b);
                }
            }
        }
    }
}
