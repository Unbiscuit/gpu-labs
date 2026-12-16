kernel void ray_tracing_gpu(global Vec3 *pixels, int width, int height, int rays, int frame) {
    int i=get_global_id(0);
    if (i<width*height) pixels[i]=ray_pixel(i%width,i/width,width,height,rays,frame);
}
kernel void compute_density_and_pressure(global const Vec2 *pos, global float *rho,
                                        global float *pressure, int n) {
    int i=get_global_id(0);
    if (i<n) density_one(i,n,pos,rho,pressure);
}
kernel void compute_forces(global const Vec2 *pos, global const Vec2 *vel,
                          global const float *rho, global const float *pressure,
                          global Vec2 *force, int n) {
    int i=get_global_id(0);
    if (i<n) force_one(i,n,pos,vel,rho,pressure,force);
}
kernel void compute_positions(global Vec2 *pos, global Vec2 *vel, global const Vec2 *force,
                             global const float *rho, int n) {
    int i=get_global_id(0);
    if (i<n) position_one(i,pos,vel,force,rho);
}
