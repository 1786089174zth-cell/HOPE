#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>
namespace a3_pingpong {

// Wire-side checks and revision history remain in the receiver. At its first
// hand commitment, choose at most one motor override for the entire flight.
class HandRouter {
 public:
  static constexpr int kCells = 34 * 20 * 2 * 2;
  template<class Scores, class Leads>
  void load(const Scores& scores, const Leads& leads) {
    if (scores.size() != 6*kCells || leads.size() != 18)
      throw std::invalid_argument("V13 route dimensions");
    samples_.clear(); risk_.clear(); values_.clear();
    for(int i=0; i<6*kCells; ++i) {
      const double x = scores[i];
      if (!(x>=0 && x<=100 && x==std::floor(x))) throw std::invalid_argument("V13 score");
      values_.push_back(static_cast<unsigned char>(x));
    }
    for(int i=0; i<18; ++i) {
      const double x = leads[i];
      if (!(x>=1 && x<=1000 && x==std::floor(x))) throw std::invalid_argument("V13 lead");
      lead_[i]=static_cast<int>(x);
    }
  }
  bool regional() const noexcept { return !samples_.empty(); }
  bool enabled() const noexcept { return regional() || !values_.empty(); }

  template<class Data>
  void load_region(const Data& samples, const Data& risk) {
    auto read=[](const auto& data, int columns) {
      if (data.size()<columns || data.size()%columns || data.size()>50000*columns)
        throw std::invalid_argument("V13 regional data dimensions");
      std::vector<int> out;
      out.reserve(data.size());
      for (int i=0; i<data.size(); ++i) {
        const double v=data[i];
        if (!(v>=-32768 && v<=32767 && v==std::floor(v)))
          throw std::invalid_argument("Invalid V13 regional value");
        out.push_back(static_cast<int>(v));
      }
      return out;
    };
    auto a=read(samples,18), b=read(risk,10);
    samples_.swap(a);
    risk_.swap(b);
    values_.clear();
  }

  // Exact integer parity with core/ft48_region.py. All inputs come from the
  // first visible hand commitment. Nothing is re-scored on later revisions.
  int region(double x, double y, double z, double vx, double vy, double vz,
             double t, int pose, int side, double radius, bool stream=true) const {
    if (!regional() || pose<0 || pose>2 || side!=-1) return 0;
    int q[8], i=0;
    for (double v : {x,y,z,vx,vy,vz,t,stream ? radius : 0.}) {
      if (!(std::abs(v)<10)) return 0;
      q[i++]=static_cast<int>(std::nearbyint(static_cast<float>(v)*1000.f));
    }
    if (q[0]<570 || q[0]>590 || q[1]<=-340 || q[1]>-100 || q[2]<1250 ||
        q[2]>=1400 || q[6]<(pose==2?420:380) || q[7]<0 || q[7]>200) return 0;
    using I=std::int64_t;
    auto accumulate=[](const std::vector<int>& src, int stride, const int* input,
                       const int* scale, int n, int r, I* out) {
      I mass=0;
      const I rr=I(r)*r;
      for (size_t j=0; j<src.size(); j+=stride) {
        I rem=rr;
        for (int k=0; k<n && rem>0; ++k) {
          const I delta=(input[k]-src[j+k])*scale[k];
          rem-=delta*delta;
        }
        if (rem<=0) continue;
        const I w=(1000*rem*rem+rr*rr/2)/(rr*rr);
        mass+=w;
        for (int k=n; k<stride; ++k) out[k-n]+=w*src[j+k];
      }
      return mass;
    };
    const int scale[]={6,10,10,1,1,1}, forecast[]={1,2,2,1,1,7,9};
    I scores[12]{}, support[3]{};
    const I m=accumulate(samples_,18,q,scale,6,550,scores);
    if (m<8000) return 0;
    const I mass=stream ? accumulate(risk_,10,q+1,forecast,7,600,support) : 0;
    if (stream && mass<8000) return 0;
    const int margin[]={50,35,100};
    int code=0;
    I best=0;
    for (int a=0; a<3; ++a) {
      const I *v=scores+4*a;
      if (v[0]*100<m*90 || v[1]*2<m || v[2]*100<m*margin[pose] || v[3]>0 ||
          (stream && support[a]*100<95*mass)) continue;
      const I value=10*v[2]+3*v[1]-3*v[3]+(a==1?2*m:0);
      if (value>best) {best=value; code=2*a+1;}
    }
    return code;
  }

  int choose(double y, double z, double vx, double vy, double vz, double t, int pose, int side) const {
    if (values_.empty() || !(t>0 && t<10) || pose<0 || pose>2 || (side!=1 && side!=-1)) return 0;
    for (double x : {y,z,vx,vy,vz}) if (!(std::abs(x)<100)) return 0;
    auto mm=[](double x){return static_cast<int>(std::nearbyint(static_cast<float>(x)*1000.f));};
    const int a=mm(y)+1000, b=mm(z)-750;
    if (a<0 || a>=1700 || b<0 || b>=1000) return 0;
    const int cell=(((a/50)*20+(b/50))*2+(mm(vx)>=2000))*2+(mm(vz)>=0);
    const int prior=pose==1 ? 1 : (pose==2 ? -1 : 0);
    int same=-10000, other=-10000, winner=-1, late=0;
    for(int j=0;j<6;++j) {
      const int sign=(j%2==0?1:-1);
      const int lag=std::max(0, lead_[pose*6+j]-mm(t));
      const int value=values_[6*cell+j]-(lag+9)/10+(prior==sign?4:0);
      if (sign==side) same=std::max(same,value);
      else if (value>other) {other=value; winner=j; late=lag;}
    }
    return values_[6*cell+winner]>=75 && other>=same+8 && late<=60 ? winner+1 : 0;
  }
 private:
  std::vector<int> samples_, risk_;
  std::vector<unsigned char> values_;
  int lead_[18]{};
};
} // namespace a3_pingpong
