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
  std::vector<double> public_cells_, public_extension_, public_prefs_, public_veto_;
  static constexpr int kCells = 34 * 20 * 2 * 2;
  template<class Scores, class Leads>
  void load(const Scores& scores, const Leads& leads) {
    if (scores.size() != 6*kCells || leads.size() != 18)
      throw std::invalid_argument("V13 route dimensions");
    samples_.clear(); risk_.clear(); cells_.clear(); values_.clear();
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
    cells_.clear();
    samples_.swap(a);
    risk_.swap(b);
    values_.clear();
  }

  template<class Data>
  void load_cells(const Data& data) {
    if (!regional() || !data.size() || data.size()%19 || data.size()>4096*19)
      throw std::invalid_argument("V13 command cell dimensions");
    std::vector<int> next;
    for (double v : data) {
      if (!(v >= -32768 && v <= 32767 && v == std::floor(v)))
        throw std::invalid_argument("V13 command cell value");
      next.push_back(static_cast<int>(v));
    }
    for (size_t j=0; j<next.size(); j+=19) {
      const int* c = next.data()+j;
      if ((c[0]!=0 && c[0]!=1) || (c[1]!=1 && c[1]!=-1) || (c[2]!=3 && c[2]!=5))
        throw std::invalid_argument("V13 command cell stroke");
      for (int d=0; d<8; ++d)
        if (c[3+d] >= c[11+d]) throw std::invalid_argument("V13 empty cell");
    }
    cells_.swap(next);
  }

  bool reviewed() const noexcept { return !public_cells_.empty(); }
  template<class V>
  void load_reviewed(const V& cells,const V& extension,const V& prefs,const V& veto) {
    if (!regional()) throw std::invalid_argument("Missing regional base");
    auto get=[](const V& v,int width,int total) {
      if (v.size()!=total*width) throw std::invalid_argument("V13 public table shape");
      std::vector<double> out;
      for (int i=0;i<v.size();++i) {
        double a=v[i];
        if (!std::isfinite(a) || std::abs(a)>32767 || (width==18 && a!=std::floor(a)))
          throw std::invalid_argument("Invalid V13 public value");
        out.push_back(a);
      }
      for(int j=0;j<total*width;j+=width) {
        auto* c=out.data()+j;
        if(c[0]!=0 && c[0]!=1) throw std::invalid_argument("V13 source");
        if(width==18) {
          if(c[17]<2 || c[10]>-750) throw std::invalid_argument("V13 public support");
          for(int d=0;d<8;d++) if(c[1+d]>=c[9+d]) throw std::invalid_argument("V13 range");
        } else {
          if(std::abs(c[1])!=1 || (width==12 && (c[2]<1 || c[2]>6 || c[2]!=std::floor(c[2]) || c[3]<=0))
             || (width==11 && (c[1]!=1 || c[2]<=0 || c[2]>1))) throw std::invalid_argument("V13 preference");
        }
      }
      return out;
    };
    auto a=get(cells,18,733),b=get(extension,18,1),p=get(prefs,12,4),v=get(veto,11,3);
    public_cells_.swap(a); public_extension_.swap(b); public_prefs_.swap(p); public_veto_.swap(v);
  }

  // Once per flight at the first *stroke* commitment, after region() at hand lock.
  // An 8 denotes a forehand motor motion. It is never a wire stroke or a hand sign.
  int reviewed_motor(double x,double y,double z,double vx,double vy,double vz,double lead,
                     int pose,int side,double radius,bool stream,int base,bool recovered) const {
    if (!reviewed() || pose!=0 || !recovered || base<1 || base>6 || std::abs(side)!=1 || radius<0) return 0;
    const double a[]={x,y,z,vx,vy,vz,lead,stream?radius:0.};
    const double scale[]={.045,.038,.036,.36,.38,.38,.068,.09};
    int q[8];
    for(int d=0;d<8;d++){
      if (!(std::abs(a[d])<10.)) return 0;
      q[d]=static_cast<int>(std::nearbyint(static_cast<float>(a[d])*1000.f));
    }
    auto match=[&](const std::vector<double>& tab){
      for(size_t h=0;h<tab.size();h+=18) {
        const double* c=tab.data()+h;
        if(c[0]!=int(stream)) continue;
        int j=0;
        for(;j<8 && q[j]>=c[j+1] && q[j]<c[j+9];++j){}
        if(j==8)return true;
      }
      return false;
    };
    auto norm2=[&](const double* c){
      double value=0;
      for(int i=0;i<8;i++){double d=(a[i]-c[i])/scale[i]; value+=d*d;}
      return value;
    };
    if (-y>=.78 && lead>=.36-1e-6 && side==1 && base==5 &&
        ((-y>=.80 && match(public_cells_)) || match(public_extension_))) {
      for(size_t i=0;i<public_veto_.size();i+=11) {
        const double* v=public_veto_.data()+i;
        if(v[0]==int(stream) && v[1]==side && norm2(v+3)<=v[2]*v[2]) return 0;
      }
      return 8;
    }
    if(-y<.68)for(size_t i=0;i<public_prefs_.size();i+=12) {
      const double* p=public_prefs_.data()+i;
      if(p[0]==int(stream) && p[1]==side && std::abs(y-p[5])<scale[1] && norm2(p+4)<=p[3]){
        const int code=static_cast<int>(p[2]);
        if(!stream || (code%2?1:-1)==side)return code;
      }
    }
    return 0;
  }

  // Exact integer parity with core/ft48_region.py. All inputs come from the
  // first visible hand commitment. Nothing is re-scored on later revisions.
  int region(double x, double y, double z, double vx, double vy, double vz,
             double t, int pose, int side, double radius, bool stream=true) const {
    if (!regional() || pose<0 || pose>2) return 0;
    int q[8], i=0;
    for (double v : {x,y,z,vx,vy,vz,t,stream ? radius : 0.}) {
      if (!(std::abs(v)<10)) return 0;
      q[i++]=static_cast<int>(std::nearbyint(static_cast<float>(v)*1000.f));
    }
    if (pose==0 && q[2]>=1250 && q[2]<1400 && q[6]>=370 && q[7]>=0 && q[7]<=200) {
      for (size_t j=0; j<cells_.size(); j+=19) {
        const int* c = cells_.data()+j;
        if (c[0]!=int(stream) || c[1]!=side) continue;
        int d=0;
        for (; d<8; ++d)
          if (q[d]<c[3+d] || q[d]>=c[11+d]) break;
        if (d==8) return c[2];
      }
    }
    if (side!=-1 || q[0]<570 || q[0]>590 || q[1]<=-340 || q[1]>-100 || q[2]<1250 ||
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
  std::vector<int> samples_, risk_, cells_;
  std::vector<unsigned char> values_;
  int lead_[18]{};
};
} // namespace a3_pingpong
