// Dumps Fuegoize / ApplyMusicalRow outputs from the real frogg3rs header.
#include "dsp/Fuegoize.hpp"
#include <cstdio>
#include <cstring>
using namespace synth_froggers::dsp;
static unsigned bits(float f){unsigned u; std::memcpy(&u,&f,4); return u;}
int main(){
  // value grid 0..1 in 1/511 steps, knob grid incl. round-half boundaries, rows 0..15
  const float knobs[] = {0.f,0.01f,0.0625f,0.0624f,0.125f,0.1875f,0.3f,0.4375f,0.5f,0.6f,0.8125f,0.9f,0.9375f,0.95f,1.f};
  for (int vi=0; vi<=511; ++vi){ float v = vi/511.0f;
    for (float k: knobs) for (int r=0;r<16;++r)
      std::printf("F %u %u %d %u\n", bits(v), bits(k), r, bits(Fuegoize(v,k,(uint8_t)r)));
  }
  for (int vi=0; vi<=127; ++vi){ float v = vi/127.0f;
    for (float c: knobs) for (float k: knobs) for (int r=0;r<14;++r)
      std::printf("M %u %u %u %d %u\n", bits(v), bits(c), bits(k), r,
        bits(FuegoStack::ApplyMusicalRow(v,c,k,(uint8_t)r,14)));
  }
}
