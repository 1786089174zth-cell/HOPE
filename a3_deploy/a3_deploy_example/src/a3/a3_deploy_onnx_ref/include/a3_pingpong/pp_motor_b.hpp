#pragma once
#include <cmath>
#include <cstdint>
namespace ft48b {
// Proposals use only the accepted HOME-frame target. The transport sign remains
// the reach/support handshake. It is never overwritten to get past its guards.
struct Plane {
  double mid=47., low_high=35., high=30.;
  bool valid() const noexcept {
    return 35<=mid && mid<=65 && 10<=high && high<=low_high && low_high<=mid;
  }
  int proposal(float home_y_m,float height_m) const noexcept {
    if (!valid() || !std::isfinite(home_y_m) || !std::isfinite(height_m)) return 0;
    const double x=-100.*home_y_m,z=100.*height_m;
    if(x< -25.)return 4;
    if(x<10.)return 6;
    if(x>=65.)return 5;
    if(z>=125.&&z<140.&&x<(z>=135.?high:low_high))return 2;
    if(z>=125.)return 3;
    return x<(z>=95.?mid:52.)?2:1;
  }
};
inline int sign(int a) noexcept {return (a==8 || (a>=1 && a<=6 && a%2))?1:(a>=1 && a<=6?-1:0);}
struct Receiver {
  int at_hand=0, code=0;
  void reset() noexcept {at_hand=code=0;}
  // Negative pending encoding is part of the existing FT48 reachable contract.
  int update(int offer,bool visible,bool hand_lock,bool stroke_lock,bool step_ok,
             bool recovered,int pose,int wire_code) noexcept {
    if(!visible || !recovered || pose!=0 || offer<1 || offer>6 || !hand_lock)return 0;
    if(!at_hand)at_hand=offer;
    if(!code && stroke_lock && wire_code>=1 && wire_code<=6){
      code=(sign(at_hand)==sign(offer))?offer:at_hand;
      if(step_ok && code==5 && wire_code==5)code=8;
    }
    return code?code:(sign(at_hand)>0?-7:-8);
  }
};
}  // namespace ft48b

#include "pp_hand_router.hpp"

namespace a3_pingpong {
// Called only after the existing receiver accepts the public packet, with the original clock.
// One instance per flight. An observed side is a transport state, not a teacher index.
struct MotorB {
  ft48b::Receiver latch;
  ft48b::Plane rule;
  static int first_offer(int offer, float y, float z, float vx, float vz, float lead) noexcept {
    const double r=-100.*y,h=100.*z;
    return offer==2 && r>=47. && r<52. && h>=85. && h<95. &&
        std::isfinite(vx) && std::isfinite(vz) && std::isfinite(lead) &&
        vx>=1.9 && vz<=0. && lead>=.30 ? 1 : offer;
  }

  int update(const HandRouter& rt,const double* p, bool stream, bool ready, int pose,
             bool visible,bool hand,bool style,int wire_code,bool low=false) {
    auto proposal=rule.proposal(p[1],p[2]);
    if (low && !latch.at_hand && hand)
      proposal=first_offer(proposal,p[1],p[2],p[3],p[5],p[6]);
    const bool step=style && wire_code==5 && rt.reviewed_motor(
      p[0],p[1],p[2],p[3],p[4],p[5],p[6],pose,int(p[8]),p[7],stream,wire_code,ready)==8;
    return latch.update(proposal,visible,hand,style,step,ready,pose,wire_code);
  }
};
}
