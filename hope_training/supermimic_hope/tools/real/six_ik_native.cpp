// Batched MuJoCo IK and first-contact geometry for the six A3 stroke clips.
#include <mujoco/mujoco.h>
#include <Eigen/Dense>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <omp.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;
using Arr = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Vec = Eigen::Vector3d;
using Rot = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>;
using Q = Eigen::Matrix<double, 10, 1>;
using J3 = Eigen::Matrix<double, 3, 10>;
using J6 = Eigen::Matrix<double, 6, 10>;
using H10 = Eigen::Matrix<double, 10, 10>;
using RowJac = Eigen::Matrix<double, 3, Eigen::Dynamic, Eigen::RowMajor>;

struct Scratch {
    mjData* d;
    RowJac jp, jr;
    std::vector<double> before, after, velocity, base_velocity;
    explicit Scratch(const mjModel* m): d(mj_makeData(m)), jp(3,m->nv), jr(3,m->nv),
        before(m->nq), after(m->nq), velocity(m->nv), base_velocity(m->nv) {}
    ~Scratch(){ mj_deleteData(d); }
};

class Batch {
    std::unique_ptr<mjModel, decltype(&mj_deleteModel)> m{nullptr, mj_deleteModel};
    std::vector<std::unique_ptr<Scratch>> workers;
    int nt, site, body, blade, ball, ball_q, table;
    std::array<int,31> qpos{}, qvel{};
    std::vector<int> adapt, distal, obstacles;
    Eigen::Matrix<double,Eigen::Dynamic,3,Eigen::RowMajor> polygon;
    double face_mid;
    int geom(const char* name) const {
        int id=mj_name2id(m.get(),mjOBJ_GEOM,name);
        if(id<0) throw std::runtime_error(std::string("Missing geom ")+name);
        return id;
    }
    static Vec vec(const double* a){return Eigen::Map<const Vec>(a);}
    static Rot rot(const double* a){return Eigen::Map<const Rot>(a);}
    void body_pose(const double* row, const double* delta, double* q) const {
        std::copy_n(row,7,q);
        for(int j=0;j<31;++j)q[qpos[j]]=row[7+j];
        for(int j=0;j<10;++j)q[qpos[adapt[j]]]+=row[38]*delta[j]+(j>=3 ? row[39]*delta[j+7] : 0.);
    }
    void jacobian(Scratch& w) const {
        mj_comPos(m.get(),w.d);
        mj_jacSite(m.get(),w.d,w.jp.data(),w.jr.data(),site);
    }
    // AABB rejection is a lower bound; the nearby pairs use the actual collision shapes.
    bool enough_clearance(Scratch& w,double gap) const {
        for(int a:distal){
            auto bounds=[&](int g,Vec& ctr,Vec& half){
                const double* box=m->geom_aabb+6*g;
                const Rot R=rot(w.d->geom_xmat+9*g);
                ctr=vec(w.d->geom_xpos+3*g)+R*vec(box);
                half=R.cwiseAbs()*vec(box+3);
            };
            Vec ca,ha;bounds(a,ca,ha);
            for(int b:obstacles){
                if((vec(w.d->geom_xpos+3*a)-vec(w.d->geom_xpos+3*b)).squaredNorm()>
                   std::pow(m->geom_rbound[a]+m->geom_rbound[b]+gap,2))continue;
                Vec cb,hb;bounds(b,cb,hb);
                if(((ca-cb).cwiseAbs()-ha-hb).cwiseMax(0.).squaredNorm()>=gap*gap)continue;
                if(mj_geomDistance(m.get(),w.d,a,b,gap+.001,nullptr)<gap) return false;
            }
        }
        return true;
    }
public:
    Batch(const std::string& xml,const std::vector<std::string>& joints,const std::vector<int>& adapted,
          const Arr& outline,double mid,int threads,double table_y=-.34):nt(threads),adapt(adapted),face_mid(mid){
        char error[2048]={}; m.reset(mj_loadXML(xml.c_str(),nullptr,error,sizeof(error)));
        if(!m)throw std::runtime_error(error);
        if(joints.size()!=31||adapt.size()!=10||nt<1||outline.ndim()!=2||outline.shape(1)!=3)
            throw std::runtime_error("Invalid robot specification");
        for(int j=0;j<31;++j){
            int id=mj_name2id(m.get(),mjOBJ_JOINT,joints[j].c_str());
            if(id<0)throw std::runtime_error(joints[j]);
            qpos[j]=m->jnt_qposadr[id];qvel[j]=m->jnt_dofadr[id];
        }
        site=mj_name2id(m.get(),mjOBJ_SITE,"right_racket");blade=geom("right_racket_collision");
        body=m->site_bodyid[site];ball=geom("gate3_ball_collision");
        ball_q=m->jnt_qposadr[m->body_jntadr[m->geom_bodyid[ball]]];
        table=geom("gate3_table_collision");
        if(m->geom_bodyid[table]!=0)throw std::runtime_error("Table coordinate system changed");
        m->geom_pos[3*table]=1.95;m->geom_pos[3*table+1]=table_y;
        for(auto n:{"right_elbow_collision","right_wrist_roll_collision","right_wrist_pitch_collision",
                    "right_wrist_yaw_collision","right_hand_palm_collision","right_hand_thumb_collision",
                    "right_hand_finger_collision","right_racket_handle_collision","right_racket_collision"})distal.push_back(geom(n));
        for(auto n:{"torso_collision","pelvis_collision","head_pitch_collision","left_elbow_collision",
                    "left_wrist_yaw_collision","left_hand_collision","right_knee_collision"})obstacles.push_back(geom(n));
        obstacles.push_back(table);
        polygon=Eigen::Map<const Eigen::Matrix<double,Eigen::Dynamic,3,Eigen::RowMajor>>(outline.data(),outline.shape(0),3);
        for(int j=0;j<nt;++j)workers.emplace_back(std::make_unique<Scratch>(m.get()));
    }
    template<bool with_jacobian>
    Arr fit(const Arr& state,const Arr& target,const Arr& cmd,const Arr& seed,const Arr& bounds,
            int sign,double offset,double lift) {
        return solve<with_jacobian>(state,target,cmd,seed,bounds,sign,offset,lift,nullptr,0.);
    }
    // The source is the public lock pose, never a test-set route or future actor input.
    // A secondary grip direction removes the remaining free roll about the normal.
    Arr fit_grip(const Arr& state,const Arr& target,const Arr& cmd,const Arr& seed,
                 const Arr& bounds,const Arr& wrist_vector,double strength) {
        if (target.ndim()!=2 || target.shape(1)!=3 || wrist_vector.ndim()!=2 ||
            wrist_vector.shape(0)!=target.shape(0) || wrist_vector.shape(1)!=3 ||
            !(strength>0. && strength<=2.))throw std::invalid_argument("Invalid IK grip target");
        for(int i=0;i<target.shape(0);++i) {
            const Vec axis=vec(wrist_vector.data()+3*i);
            if(!axis.allFinite() || axis.norm()<1e-6) throw std::invalid_argument("Invalid wrist axis");
        }
        return solve<true>(state,target,cmd,seed,bounds,-1,0.,0.,wrist_vector.data(),strength);
    }
private:
    template<bool with_jacobian>
    Arr solve(const Arr& state,const Arr& target,const Arr& cmd,const Arr& seed,const Arr& bounds,
              int sign,double offset,double lift,const double* grip,double strength) {
        if (target.ndim()!=2 || target.shape(1)!=3 || state.size()!=75 || cmd.ndim()!=2 ||
            cmd.shape(0)!=target.shape(0) || cmd.shape(1)!=3 || seed.ndim()!=2 ||
            seed.shape(0)!=target.shape(0) || seed.shape(1)!=10 || bounds.size()!=20)
            throw std::invalid_argument("Invalid IK dimensions");
        // output: 10 pose offsets, 7 arm rates, position/face/speed residuals
        constexpr int width=with_jacobian?44:20;
        const int n=target.shape(0);Arr result({n,width}); const double *s=state.data(),*p=target.data(),*v=cmd.data(),
            *initial=seed.data(),*box=bounds.data();double* out=result.mutable_data();
        {py::gil_scoped_release release;
        #pragma omp parallel for num_threads(nt) schedule(dynamic,16)
        for(int i=0;i<n;++i){
            Scratch& w=*workers[omp_get_thread_num()];const mjModel* robot=m.get();
            std::copy_n(robot->qpos0,robot->nq,w.d->qpos);std::copy_n(s,7,w.d->qpos);
            std::fill(w.base_velocity.begin(),w.base_velocity.end(),0.);
            std::copy_n(s+7,6,w.base_velocity.begin());
            for(int j=0;j<31;++j){w.d->qpos[qpos[j]]=s[13+j];w.base_velocity[qvel[j]]=s[44+j];}
            const Vec point=vec(p+3*i), speed=vec(v+3*i), command=speed.normalized();
            const Vec normal_goal=(command+Vec(0,0,lift)).normalized();
            Vec inward(0,point.y()>0?-.6:.6,.8);
            const Vec aim=point-normal_goal*(sign>0?.0204:.0336)+offset*(inward-normal_goal*normal_goal.dot(inward));
            Q lo,hi,x,regular; for(int j=0;j<10;++j){
                lo[j]=box[j];hi[j]=box[10+j];x[j]=std::clamp(initial[10*i+j],lo[j],hi[j]);
                regular[j]=j<3?.42:.14;
            }
            J3 linear;Vec center,normal;
            for(int k=0;k<=26;++k){
                for(int j=0;j<10;++j)w.d->qpos[qpos[adapt[j]]]=s[13+adapt[j]]+x[j];
                mj_kinematics(robot,w.d);jacobian(w);center=vec(w.d->site_xpos+3*site);
                normal=sign*rot(w.d->site_xmat+9*site).col(1);
                J6 J;
                for(int j=0;j<10;++j){
                    linear.col(j)=w.jp.col(qvel[adapt[j]]);
                    J.col(j).head<3>()=20*linear.col(j);
                    J.col(j).tail<3>()=3*w.jr.col(qvel[adapt[j]]).cross(normal);
                }
                if(k==26||(!grip && (aim-center).norm()<.001 && normal.dot(normal_goal)>.99995))break;
                Eigen::Matrix<double,6,1> rhs;rhs<<20*(aim-center),3*(normal_goal-normal);
                H10 h=J.transpose()*J;
                h.diagonal().array()+=regular.array().square()+.1;
                Q g=J.transpose()*rhs-(regular.array().square()*x.array()).matrix();
                if(grip) {
                    const Vec axis=(vec(w.d->xpos+3*body)-center).normalized();
                    const Vec preferred=vec(grip+3*i).normalized();
                    // Both are unit vectors, hence a bounded orientation residual.
                    J3 Jg;
                    for(int j=0;j<10;++j)
                        Jg.col(j)=strength*w.jr.col(qvel[adapt[j]]).cross(axis);
                    h.noalias()+=Jg.transpose()*Jg;
                    g.noalias()+=Jg.transpose()*(strength*(preferred-axis));
                }
                Q step=h.ldlt().solve(g);bool blocked=false;
                for(int j=0;j<10;++j)if((x[j]<=lo[j]+1e-7&&step[j]<0)||(x[j]>=hi[j]-1e-7&&step[j]>0)){
                    h.row(j).setZero();h.col(j).setZero();h(j,j)=1.;g[j]=0;blocked=true;
                }
                if(blocked)step=h.ldlt().solve(g);
                step*=std::min(1.,.22/std::max(.0001,step.cwiseAbs().maxCoeff()));
                Q next=(x+step).cwiseMax(lo).cwiseMin(hi);
                if((next-x).squaredNorm()<1e-12)break;
                x=next;
            }
            const auto arm=linear.rightCols<7>();
            const Vec missing=speed-w.jp*Eigen::Map<Eigen::VectorXd>(w.base_velocity.data(),robot->nv);
            Eigen::Matrix3d h=arm*arm.transpose();h.diagonal().array()+=.035*.035;
            Eigen::Matrix<double,7,1> rate=arm.transpose()*h.ldlt().solve(missing);
            double* o=out+i*width;std::copy_n(x.data(),10,o);std::copy_n(rate.data(),7,o+10);
            o[17]=(center-aim).norm();o[18]=normal.dot(command);o[19]=(arm*rate-missing).norm();
            if constexpr(with_jacobian) {
                for(int r=0;r<3;r++){
                    o[41+r]=missing[r];
                    for(int k=0;k<7;k++)o[20+7*r+k]=arm(r,k);
                }
            }
        }}
        return result;
    }
public:
    // Direct waist + arm solve using the FT48 seeded joint costs. The analytic
    // MuJoCo Jacobian is compared against the released finite-difference solver.
    Arr direct_ik(const Arr& hold,const Arr& targets,const Arr& speeds,const Arr& seed,
                  const Arr& bounds,int sign) {
        if (hold.size()!=38 || targets.ndim()!=2 || targets.shape(1)!=3 ||
            speeds.ndim()!=2 || speeds.shape(1)!=3 || speeds.shape(0)!=targets.shape(0) ||
            seed.size()!=10 || bounds.size()!=20 || (sign!=1 && sign!=-1))
            throw std::invalid_argument("Invalid direct IK inputs");
        const int n=targets.shape(0);
        Arr result({n,24});
        auto* dest=result.mutable_data();
        const double *h=hold.data(),*p=targets.data(),*v=speeds.data(),*b=bounds.data();
        const Q init=Eigen::Map<const Q>(seed.data());
        const Q cost=(Q()<<4,6,6,1,1,1,2.5,2,5,5).finished();
        const Q roll=(Q()<<4,1,6,3,1,3,4,4,8,8).finished();
        const Q cost_v=(Q()<<5,8,8,1,1,1,1.2,3,8,8).finished();
        const Q vmax=.9*(Q()<<2.2,1.5,1.5,8,8,8,7,6,2,2).finished();
        const Q box=(Q()<<10,10,10,9,9,9,9,.9,.25,.4).finished();
        for(int j=0;j<10;++j) if(!std::isfinite(b[j]) || !(b[10+j]>b[j]) || !init.allFinite())
            throw std::invalid_argument("Invalid direct IK bounds or seed");
        for(int j=0;j<n;++j) if(!vec(v+3*j).allFinite() || vec(v+3*j).norm()<1.e-7 || !vec(p+3*j).allFinite())
            throw std::invalid_argument("Invalid direct IK goal");
        {py::gil_scoped_release release;
        #pragma omp parallel for num_threads(nt) schedule(dynamic,8)
        for(int i=0;i<n;++i){
            Scratch& w=*workers[omp_get_thread_num()];
            std::copy_n(m->qpos0,m->nq,w.d->qpos);
            std::copy_n(h,7,w.d->qpos);
            for(int j=0;j<31;++j)w.d->qpos[qpos[j]]=h[7+j];
            const Vec target=vec(p+3*i), speed=vec(v+3*i), normal=speed.normalized();
            Q anchor=init;
            bool pass0=false;
            for(int stage=0;stage<2;++stage){
                Q low=Eigen::Map<const Q>(b), high=Eigen::Map<const Q>(b+10);
                if(stage)low[4]+=.14;
                low=low.cwiseMax(anchor-box);high=high.cwiseMin(anchor+box);
                const Q weights=stage?roll:cost;
                Q x=anchor.cwiseMax(low).cwiseMin(high);
                J3 lin; Vec center,face;
                for(int k=0;k<=150;++k){
                    for(int j=0;j<10;++j)w.d->qpos[qpos[adapt[j]]]=x[j];
                    mj_kinematics(m.get(),w.d);jacobian(w);
                    center=vec(w.d->site_xpos+3*site);
                    face=sign*rot(w.d->site_xmat+9*site).col(1);
                    J6 J;
                    for(int j=0;j<10;++j){
                        lin.col(j)=w.jp.col(qvel[adapt[j]]);
                        J.col(j).head<3>()=lin.col(j)/weights[j];
                        J.col(j).tail<3>()=.20*w.jr.col(qvel[adapt[j]]).cross(face)/weights[j];
                    }
                    if(k==150)break;
                    Eigen::Matrix<double,6,1> error;error<<target-center,.20*(normal-face);
                    Eigen::Matrix<double,6,6> hess=J*J.transpose();
                    hess.diagonal().array()+=.0003;
                    Q pull=.025*(anchor-x).cwiseProduct(weights);
                    Q dx=(pull+J.transpose()*hess.ldlt().solve(error-J*pull)).cwiseQuotient(weights);
                    x=(x+dx.cwiseMin(.08).cwiseMax(-.08)).cwiseMax(low).cwiseMin(high);
                }
                double dp=(target-center).norm(),cos=normal.dot(face);
                const bool pass=dp<=.03 && cos>=.984807753012208;
                if(stage && pass0 && !pass)break;
                Q dq=Q::Zero();
                J3 A=lin*cost_v.cwiseInverse().asDiagonal();
                for(int k=0;k<4;++k){
                    Eigen::Matrix3d M=A*A.transpose();
                    M.diagonal().array()+=.0001;
                    Q step=(A.transpose()*M.ldlt().solve(speed-lin*dq)).cwiseQuotient(cost_v);
                    dq+=step;
                    for(int j=0;j<10;++j)if(std::abs(dq[j])>=vmax[j])A.col(j).setZero();
                    dq=dq.cwiseMin(vmax).cwiseMax(-vmax);
                }
                double* out=dest+i*24;
                std::copy_n(x.data(),10,out);std::copy_n(dq.data(),10,out+10);
                out[20]=dp;out[21]=cos;out[22]=(speed-lin*dq).norm();out[23]=stage;
                if(stage || x[4]>=b[4]+.14-.001)break;
                pass0=pass;anchor=x;
            }
        }}
        return result;
    }
    Arr mesh(const Arr& grid,const Arr& corrections,const Arr& questions,int sign){
        // Grid: CubicSpline at the same 1 ms instants as check_window_landing.score.
        // Questions: target xyz, incoming velocity, spin, sub-tick arrival offset.
        if(corrections.ndim()!=2 || corrections.shape(1)!=17 ||
           (grid.ndim()!=2 && grid.ndim()!=3) || grid.shape(grid.ndim()-1)!=40 ||
           (grid.ndim()==3 && grid.shape(0)!=corrections.shape(0)))
            throw std::invalid_argument("Expected one shared or one per-row IK grid");
        const int n=corrections.shape(0),ticks=grid.shape(grid.ndim()-2);
        const size_t stride=grid.ndim()==3?size_t(ticks)*40:0;
        if(ticks!=151 || questions.ndim()!=2 || questions.shape(0)!=n || questions.shape(1)!=10)
            throw std::invalid_argument("Invalid contact grid or ball rows");
        Arr result({n,14});
        const double* grids=grid.data(),*params=corrections.data(),*balls=questions.data();
        double* result_data=result.mutable_data();
        {py::gil_scoped_release release;
        #pragma omp parallel for num_threads(nt) schedule(dynamic,8)
        for(int i=0;i<n;++i){
            const double* base=grids+stride*i;
            Scratch& w=*workers[omp_get_thread_num()];const double* q=balls+10*i,*delta=params+17*i;
            double* o=result_data+14*i;std::fill_n(o,14,0.);o[0]=0;
            const Vec center=vec(q),v=vec(q+3),spin=vec(q+6);
            const Vec accel=Vec(0,0,-9.81)-.12453915600992894*v.norm()*v+.00379260504480258*spin.cross(v);
            std::copy_n(m->qpos0,m->nq,w.d->qpos);
            for(int k=1;k<ticks-1;++k){
                const double age=(k-75)*.001-q[9];const Vec pos=center+age*v+.5*age*age*accel;
                body_pose(base+k*40,delta,w.d->qpos);std::copy_n(pos.data(),3,w.d->qpos+ball_q);
                mj_kinematics(m.get(),w.d);
                bool body_hit=false;
                for(int g:distal)if(g!=blade && (vec(w.d->geom_xpos+3*g)-pos).squaredNorm()<std::pow(m->geom_rbound[g]+.02,2)){
                    if(mj_geomDistance(m.get(),w.d,ball,g,.04,nullptr)<=0){body_hit=true;break;}
                }
                if(body_hit){o[0]=4;break;}
                const Vec site_pos=vec(w.d->site_xpos+3*site);
                if((pos-site_pos).squaredNorm()>.13*.13)continue;
                double pair[6];
                if(mj_geomDistance(m.get(),w.d,ball,blade,.15,pair)>0)continue;
                const Rot R=rot(w.d->site_xmat+9*site);const Vec local=R.transpose()*(pos-site_pos);
                if(sign*(local.y()-face_mid)<=0){o[0]=2;break;}
                double edge=1.;for(int j=0;j<polygon.rows();++j)edge=std::min(edge,polygon(j,0)*local.x()+polygon(j,1)*local.z()-polygon(j,2));
                if(edge<.001){o[0]=3;break;}
                std::copy_n(m->qpos0,m->nq,w.before.data());std::copy_n(m->qpos0,m->nq,w.after.data());
                body_pose(base+(k-1)*40,delta,w.before.data());body_pose(base+(k+1)*40,delta,w.after.data());
                mj_differentiatePos(m.get(),w.velocity.data(),.002,w.before.data(),w.after.data());
                mj_comPos(m.get(),w.d);mj_jac(m.get(),w.d,w.jp.data(),nullptr,pair+3,body);
                const Vec speed=w.jp*Eigen::Map<Eigen::VectorXd>(w.velocity.data(),m->nv);
                const Vec normal=R.col(1)*sign, incoming=v+age*accel;
                if((incoming-speed).dot(normal)>=0){o[0]=2;break;}
                o[0]=1;std::copy_n(pos.data(),3,o+1);std::copy_n(incoming.data(),3,o+4);
                std::copy_n(speed.data(),3,o+7);std::copy_n(normal.data(),3,o+10);o[13]=(k-75)*.001;
                break;
            }
        }}
        return result;
    }
    Arr clear(const Arr& grid,const Arr& corrections){
        if(corrections.ndim()!=2 || corrections.shape(1)!=17 ||
           (grid.ndim()!=2 && grid.ndim()!=3) || grid.shape(grid.ndim()-1)!=40 ||
           (grid.ndim()==3 && grid.shape(0)!=corrections.shape(0)))
            throw std::invalid_argument("Expected one shared or one per-row IK grid");
        const int n=corrections.shape(0),ticks=grid.shape(grid.ndim()-2);
        const size_t stride=grid.ndim()==3?size_t(ticks)*40:0;
        Arr result(n);
        const double* grids=grid.data(),*params=corrections.data();double* o=result.mutable_data();
        {py::gil_scoped_release release;
        #pragma omp parallel for num_threads(nt) schedule(dynamic,4)
        for(int i=0;i<n;++i){
            const double* base=grids+stride*i;
            Scratch& w=*workers[omp_get_thread_num()];o[i]=1;std::copy_n(m->qpos0,m->nq,w.d->qpos);
            for(int k=0;k<ticks;++k){
                body_pose(base+40*k,params+17*i,w.d->qpos);mj_kinematics(m.get(),w.d);
                if(!enough_clearance(w,.01)){o[i]=0;break;}
            }
        }}
        return result;
    }
};
PYBIND11_MODULE(six_ik_native,m){
    py::class_<Batch>(m,"Batch").def(py::init<const std::string&,const std::vector<std::string>&,
        const std::vector<int>&,const Arr&,double,int,double>(), py::arg("xml"), py::arg("joints"), py::arg("adapted"),
        py::arg("outline"), py::arg("mid"), py::arg("threads"), py::arg("table_y")=-.34).def("fit",&Batch::fit<false>)
        .def("fit_with_jacobian",&Batch::fit<true>).def("fit_grip",&Batch::fit_grip)
        .def("direct_ik",&Batch::direct_ik)
        .def("mesh",&Batch::mesh).def("clear",&Batch::clear);
}
