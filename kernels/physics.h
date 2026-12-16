// Shared equations. OpenCL supplies the math built-ins; C++ uses <cmath>.
#ifdef __OPENCL_VERSION__
#pragma OPENCL FP_CONTRACT OFF
#define DEVICE global
#define MODEL inline
#else
#include <cmath>
using std::sqrt;
#define DEVICE
#define MODEL static inline
#endif

typedef struct { float x, y; } Vec2;
typedef struct { float x, y, z; } Vec3;

MODEL Vec3 v3(float x, float y, float z) { Vec3 a = {x,y,z}; return a; }
MODEL Vec3 plus3(Vec3 a, Vec3 b) { return v3(a.x+b.x,a.y+b.y,a.z+b.z); }
MODEL Vec3 diff3(Vec3 a, Vec3 b) { return v3(a.x-b.x,a.y-b.y,a.z-b.z); }
MODEL Vec3 scale3(Vec3 a, float s) { return v3(a.x*s,a.y*s,a.z*s); }
MODEL float dot3(Vec3 a, Vec3 b) { return a.x*b.x+a.y*b.y+a.z*b.z; }

MODEL float random01(unsigned int *state) {
    unsigned int x=*state;
    x ^= x<<13; x ^= x>>17; x ^= x<<5;
    *state=x;
    return (x>>8)*(1.f/16777216.f);
}
MODEL Vec3 random_ball(unsigned int *state) {
    Vec3 v;
    do {
        v.x=2.f*random01(state)-1.f;
        v.y=2.f*random01(state)-1.f;
        v.z=2.f*random01(state)-1.f;
    } while (dot3(v,v)>=1.f);
    return v;
}

MODEL float hit_sphere(Vec3 origin, Vec3 dir, Vec3 center, float radius, float limit) {
    Vec3 delta=diff3(origin,center);
    float a=dot3(dir,dir), b=dot3(delta,dir);
    float disc=b*b-a*(dot3(delta,delta)-radius*radius);
    if (disc <= 0.f) return limit;
    float root=sqrt(disc);
    float t=(-b-root)/a;
    if (t>0.001f && t<limit) return t;
    t=(-b+root)/a;
    return t>0.001f && t<limit ? t : limit;
}

MODEL Vec3 ray_pixel(int x, int y, int width, int height, int samples, int frame) {
    unsigned int state=(unsigned int)(y*width+x+1)*747796405u + (unsigned int)frame*2891336453u;
    if (state==0) state=1;
    Vec3 sum=v3(0,0,0), eye=v3(13.f,2.f,3.f+0.1f*frame);
    Vec3 ball=v3(0,0,-1), ground=v3(0,-1000.5f,-1);
    for (int sample=0; sample<samples; ++sample) {
        float u=(x+random01(&state))/width, v=(y+random01(&state))/height;
        Vec3 screen=plus3(v3(3.02374f,-1.22628f,3.4122f),
                          plus3(scale3(v3(1.18946f,0,-5.15434f),u),
                                scale3(v3(-0.509421f,3.48757f,-0.117559f),v)));
        Vec3 origin=eye, dir=diff3(screen,eye);
        float factor=1.f;
        for (int depth=0; depth<50; ++depth) {
            float near_ball=hit_sphere(origin,dir,ball,0.5f,1e30f);
            float t=hit_sphere(origin,dir,ground,1000.f,near_ball);
            if (t==1e30f) break;
            origin=plus3(origin,scale3(dir,t));
            Vec3 normal=t<near_ball ? scale3(diff3(origin,ground),0.001f) :
                                     scale3(diff3(origin,ball),2.f);
            dir=plus3(normal,random_ball(&state));
            factor*=0.5f;
        }
        float sky=0.5f*(dir.y/sqrt(dot3(dir,dir))+1.f);
        sum=plus3(sum,scale3(v3(1.f-0.5f*sky,1.f-0.3f*sky,1.f),factor));
    }
    return v3(sqrt(sum.x/samples),sqrt(sum.y/samples),sqrt(sum.z/samples));
}

#define RADIUS 16.f
#define MASS 65.f
#define PI_F 3.14159265358979323846f
#define POLY6 (315.f/(65.f*PI_F*68719476736.f))
#define SPIKY (-45.f/(PI_F*16777216.f))
#define VISC_LAP (-SPIKY)

MODEL void density_one(int i, int n, DEVICE const Vec2 *pos, DEVICE float *rho,
                       DEVICE float *pressure) {
    float sum=0.f;
    for (int j=0; j<n; ++j) {
        float dx=pos[j].x-pos[i].x, dy=pos[j].y-pos[i].y;
        float h=RADIUS*RADIUS-(dx*dx+dy*dy);
        if (h>0.f) sum+=MASS*POLY6*h*h*h;
    }
    rho[i]=sum;
    pressure[i]=2000.f*(sum-1000.f);
}

MODEL void force_one(int i, int n, DEVICE const Vec2 *pos, DEVICE const Vec2 *vel,
                     DEVICE const float *rho, DEVICE const float *pressure, DEVICE Vec2 *force) {
    Vec2 f={0.f,0.f};
    for (int j=0; j<n; ++j) {
        float dx=pos[j].x-pos[i].x, dy=pos[j].y-pos[i].y;
        float r2=dx*dx+dy*dy;
        if (r2>0.f && r2<RADIUS*RADIUS) {
            float r=sqrt(r2), h=RADIUS-r;
            float p=-MASS*(pressure[i]+pressure[j])/(2.f*rho[j])*SPIKY*h*h/r;
            float visc=250.f*MASS/rho[j]*VISC_LAP*h;
            f.x+=p*dx+visc*(vel[j].x-vel[i].x);
            f.y+=p*dy+visc*(vel[j].y-vel[i].y);
        }
    }
    f.y += (12000.f*-9.8f)*rho[i];
    force[i]=f;
}

MODEL void position_one(int i, DEVICE Vec2 *pos, DEVICE Vec2 *vel,
                        DEVICE const Vec2 *force, DEVICE const float *rho) {
    float dt=0.0008f;
    Vec2 v=vel[i], p=pos[i];
    v.x+=dt*force[i].x/rho[i]; v.y+=dt*force[i].y/rho[i];
    p.x+=dt*v.x; p.y+=dt*v.y;
    if (p.x<RADIUS) { p.x=RADIUS; v.x*=-0.5f; }
    if (p.x>800.f-RADIUS) { p.x=800.f-RADIUS; v.x*=-0.5f; }
    if (p.y<RADIUS) { p.y=RADIUS; v.y*=-0.5f; }
    if (p.y>600.f-RADIUS) { p.y=600.f-RADIUS; v.y*=-0.5f; }
    pos[i]=p; vel[i]=v;
}
