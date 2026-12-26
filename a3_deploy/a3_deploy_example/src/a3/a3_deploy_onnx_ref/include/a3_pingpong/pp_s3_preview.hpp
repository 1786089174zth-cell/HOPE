#pragma once
#include <cmath>
#include <cstdint>
namespace a3_pingpong {
// Diagnostic parity only. Input is the first committed motor packet expressed
// in HOME coordinates. Wire-side routing, acceptance and clock stay unchanged.
struct S3Preview {
 static int choose(const float* packet, int pose, bool fresh) {
   if (!fresh || pose != 0 || std::abs(packet[8]) != 1.f) return 0;
   int q[8];
   for(int i=0;i<8;i++) {
     if (!(std::abs(packet[i]) < 10.f)) return 0;
     q[i]=static_cast<int>(std::nearbyint(packet[i]*1000.f));
   }
   if (q[6]<370 || q[7]<0 || q[7]>200) return 0;
   const int center[] = {595,-320,1290,2430,370,580};
   std::int64_t d[2] = {};
   for(int i=0;i<6;i++) {
     const std::int64_t a=q[i]-center[i];
     d[i/3]+=a*a;
   }
   return d[0]<=400 && d[1]<=250000 ? 7 : 0;
 }
};
}
