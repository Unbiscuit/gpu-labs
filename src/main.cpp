#include "bench.hpp"
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

static std::filesystem::path executable_directory() {
    std::wstring name(32768,L'\0');
    auto size=GetModuleFileNameW(nullptr,name.data(),static_cast<DWORD>(name.size()));
    if(!size || size>=name.size()) throw std::runtime_error("Cannot locate the executable");
    name.resize(size);
    return std::filesystem::path(name).parent_path();
}

int main() {
    try {
        const auto directory=executable_directory();
        GPU gpu(directory/"kernels");
        Results result(directory/"run");
        std::ofstream metadata(result.dir/"environment.txt");
        for(std::ostream* out:std::vector<std::ostream*>{&std::cout,&metadata}) {
            *out<<"Device: "<<gpu.name<<"\nDriver: "<<gpu.driver<<"\nGCC: "<<__VERSION__
                <<"\nOpenMP threads: "<<omp_get_max_threads()<<"\n";
        }
        algebra(gpu,result);
        streams(gpu,result);
        rays(gpu,result);
        fluid(gpu,result);
        std::cout<<"All five tasks passed verification. Results saved in run.\n";
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n'; return 1;}
}
