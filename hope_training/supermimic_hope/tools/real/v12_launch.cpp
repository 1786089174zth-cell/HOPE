// Seeded, benchmark-independent incoming trajectories. Output 9 launch values,
// 10 crossing values and 250 camera samples in the Planner's table frame.
#include "hope_planner_cpp/ball_dynamics.hpp"
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

using namespace hope_planner_cpp;
using Row = std::array<double, 19 + 250 * 3>;

static bool generate(Row& row, unsigned seed, int group, double home, double noise) {
  std::mt19937 rng(seed);
  auto u = [&](double a, double b) { return std::uniform_real_distribution<>(a,b)(rng); };
  BallPhysics bp;
  bp.drag_k = .12453915600992894;
  bp.magnus_k = .00399279130564425;
  bp.restitution_v = .9373319241133231;
  bp.table_tangential_gain = .41642144985036184;
  bp.table_friction_cap_mu = .218520906499864;
  constexpr double dt = .001;
  std::normal_distribution<double> jitter(0.,noise);
  for (int attempt=0; attempt<512; ++attempt) {
    const bool fast = group < 2;
    double x = u(group==1 ? .51 : .15,1.22), y = u(-1.49,-.035);
    double speed = u(fast ? 4.25 : 1.9,fast ? 7.2 : 6.6), angle = u(-.40,.40);
    Vec3 p(x,y,.01999), v(-speed*cos(angle),speed*sin(angle),-u(group==1?3.2:1.25,5.1));
    Vec3 w(u(-50,50),u(-88,176),u(-70,70));
    if (u(0,1)<.33) w *= .2;
    // Cheap preselection. The authoritative filter uses the forward flight.
    Vec3 estimate=v, spin=w;
    table_contact(bp,estimate,spin);
    if (estimate.x()>=-.5 || (fast && estimate.norm()<4.2)) continue;
    double t=-x/estimate.x(), z=.78 + t*(estimate.z()-4.905*t);
    if ((group==0 && (z<.91 || z>1.32)) || (group==1 && z<1.14) ||
        (group==2 && z>1.1)) continue;
    const double origin=u(2.0,2.8);
    for (int k=0; k<1200 && p.x()<origin && p.z()>0 && v.x()<-.1; ++k) {
      p-=dt*v;
      Vec3 a=v;
      for(int iter=0;iter<2;++iter) a=v-dt*ball_acceleration(bp,a,w);
      v=a;
    }
    if (p.x()<origin || p.z()<.04 || p.z()>1.56 || v.norm()>12 || std::abs(p.y()+.7625)>1.25) continue;
    row.fill(NAN);
    auto put = [&](int i,const Vec3& a){ for(int j=0;j<3;++j) row[i+j]=a[j]; };
    put(0,p); put(3,v); put(6,w);
    int bounce=0;
    for(int k=0;k<1000;++k) {
      if(k%4==0) put(19+3*(k/4),p+Vec3(jitter(rng),jitter(rng),jitter(rng)));
      if (std::abs(p.x()-1.37)<.027 && p.z()<.1725) break;
      const bool contact = p.z()<=.020 && v.z()<0.;
      if(contact && (bounce || p.x()>=1.37 || p.x()<=0 || p.y()<=-1.525 || p.y()>=0)) break;
      Vec3 old=p, oldv=v, oldw=w;
      v+=dt*ball_acceleration(bp,v,w); p+=dt*v;
      if(contact) {
        table_contact(bp,oldv,oldw);
        v=oldv; w=oldw; p.z()=std::max(.0201,p.z()); ++bounce;
      }
      if (p.x()<=0) {
        double fraction=old.x()/(old.x()-p.x());
        Vec3 crossing=old+(p-old)*fraction;
        double height=crossing.z()+.76, rel=crossing.y()-home;
        if (bounce!=1 || height<.8 || height>1.45 || rel<-.90 || rel>.46 ||
            v.norm()<1.5 || v.norm()>5.5 || w.norm()>200) break;
        int actual=height<1 ? 2 : v.norm()<4 ? 3 : height<1.2 ? 0 : 1;
        if(actual!=group) break;
        row[9]=(k+fraction)*dt;
        put(10,crossing); put(13,v); put(16,w);
        return true;
      }
    }
  }
  return false;
}

int main(int argc,char** argv) {
  if(argc!=6) return 2;
  unsigned seed=std::stoul(argv[1]);
  int n=std::stoi(argv[2]), group=std::stoi(argv[3]);
  double home=std::stod(argv[4]), noise=std::stod(argv[5]);
  if(n<1 || n>8192 || group<0 || group>3 || noise<0) return 3;
  std::vector<Row> rows(n);
  #pragma omp parallel for schedule(dynamic,8)
  for(int i=0;i<n;++i)
    if(!generate(rows[i],seed+i,group,home,noise)) rows[i][9]=NAN;
  return std::fwrite(rows.data(),sizeof(Row),n,stdout)==size_t(n)?0:4;
}
