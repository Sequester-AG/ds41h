#include "core.h"
#include "blockhash.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
using namespace fpr;
using Clock=std::chrono::steady_clock;
namespace fpr {struct StepHandle { std::vector<StepResult> results; };}
struct CPUWorker: IWorker {
 Status dispatch(const StepInput& in, StepHandle** h) override {
   *h=new StepHandle{}; if(!in.plan)return Status::OK;
   StepResult r{};r.step=in.step;
   for(const auto& w:in.plan->work)if(w.kind=="decode" || (w.kind=="prefill" && w.last_chunk)){
     r.accepted.emplace_back(w.rid,1);r.tokens.push_back({w.rid,{17}});
   } (*h)->results.push_back(std::move(r));return Status::OK;
 }
 Status wait(StepHandle* h,std::vector<StepResult>* out)override{
   if(h){*out=std::move(h->results);delete h;}return Status::OK;
 }
};
void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
enum Mode {Normal, Control, Idle, Short, Late, Abort, Edge, Noop};
void replay(bool enabled,bool async,Mode mode,int nreq,int ntok){
 setenv("HERZ_INGRESS_FAIR",enabled?"1":"0",1);
 Geometry g;g.max_model_len=1048576;g.window_pool_bytes=600000000; g.max_prefill_tokens_per_rank=8192;
 SchedConfig c;c.async_mode=async;
 auto kv=make_kv_manager(kv_geometry(g)); auto rs=make_scheduler(g,CostParams{},c,std::move(kv));
 CoreConfig cfg;cfg.lifecycle.async_mode=async;cfg.lifecycle.log_stats=false;cfg.lifecycle.max_model_len=g.max_model_len;cfg.structured_outputs=false;
 bool last_stream=false; int pass=0,first_count=-1;double first_ms=0;
 std::vector<Rid> visits;std::string err;std::unique_ptr<ICore> core;Clock::time_point t;
 auto add=[&](Rid id,int n){v1::EngineCoreRequest r{}; r.request_id=id;r.has_sampling_params=true;r.prompt_token_ids.assign(n,101);
   r.sampling_params.has_max_tokens=true;r.sampling_params.max_tokens=(id=="stream"?200:2);
   require(core->add(r,&err)==Status::OK,"add");};
 cfg.hooks.on_call=[&](const char* op,const core::SchedOut&s,const core::GrammarOut*,const core::UpdateOut*){
   if(std::strcmp(op,"schedule"))return;
   if(mode==Abort && s.has_plan) for(auto& w:s.plan.work)require(w.rid!="r2","aborted prompt scheduled");
   last_stream=s.has_plan && std::any_of(s.plan.work.begin(),s.plan.work.end(),[](auto&w){return w.kind=="decode"&&w.rid=="stream";});
   if(pass==1&&first_count==-1){first_count=(int)visits.size();first_ms=std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
 };
 auto hash=[&](const core::VReq& r,std::vector<Hash>* hs){
   if(r.rid!="stream"&&hs->empty()){
     visits.push_back(r.rid);
     if(mode==Late && r.rid=="r0")add("r"+std::to_string(nreq),ntok);
   } core::extend_block_keys({},r.all,hs);
 };
 core=make_core(cfg,std::move(rs),{},std::make_unique<CPUWorker>(),{},hash,&err);require(bool(core),"core");
 if(mode!=Idle){add("stream",128);for(int i=0;i<30 && !last_stream;++i)core->step_once();require(last_stream,"no active decode");}
 for(int i=0;i<nreq;++i){add("r"+std::to_string(i),ntok);if(i==2 && mode==Control){v1::UtilityCall u{};u.method="is_sleeping";u.call_id=831;core->utility(u,&err);}
   if(i==2 && mode==Abort)core->abort({"r2"});}
 pass=1;t=Clock::now();core->step_once(); bool stream_first=last_stream;
 int expect=(!enabled || mode==Idle || mode==Short || mode==Noop)? nreq : (mode==Abort || mode==Control)?3 : mode==Edge?2:1;
 require(first_count==expect,"wrong admissions before first schedule");
 if(mode!=Idle)require(stream_first,"stream not scheduled at first opportunity");
 int total=nreq+(mode==Late);
 for(int i=0;i<100 && ((int)visits.size()<total || i<2);++i)core->step_once();
 require((int)visits.size()==total,"dropped or duplicated ADD");
 for(int i=0;i<total;++i)require(visits[i]=="r"+std::to_string(i),"FIFO order");
 if(mode==Control){std::vector<WireOut> out;require(core->pop_outputs(&out,0),"wire");
   bool ok=false;for(auto& x:out){if(mode==Control && x.msg.utility_output && x.msg.utility_output->call_id==831)ok=true;
   }
   require(ok,"control/abort not delivered");}
 std::cout<<"pass enabled="<<enabled<<" async="<<async<<" case="<<mode<<" arrivals="<<total<<" before_first_schedule="<<first_count<<" first_schedule_ms="<<first_ms<<"\n";
}
// Real production loop thread. The test gate only places the burst between two known decode steps.
void busy_thread(bool fair){
 setenv("HERZ_INGRESS_FAIR",fair?"1":"0",1);
 Geometry g; SchedConfig c;c.async_mode=true;auto rs=make_scheduler(g,CostParams{},c,make_kv_manager(kv_geometry(g)));
 std::mutex mu; std::condition_variable cv; bool parked=false,release=false; int observed=-1,hashed=0;
 CoreConfig cfg;cfg.structured_outputs=false;
 cfg.hooks.on_call=[&](const char* op,const core::SchedOut&s,const core::GrammarOut*,const core::UpdateOut*){
   if(std::strcmp(op,"schedule"))return;
   std::unique_lock<std::mutex> l(mu);
   if(parked && release && observed<0){observed=hashed;cv.notify_all();return;}
   if(parked || !s.has_plan)return;
   for(auto&w:s.plan.work)if(w.rid=="live" && w.kind=="decode"){
     parked=true;cv.notify_all();cv.wait(l,[&]{return release;});break;
   }
 };
 auto hash=[&](const core::VReq&r,std::vector<Hash>* h){
   if(r.rid!="live" && h->empty())++hashed;
   core::extend_block_keys({},r.all,h);
 };
 std::string err; auto core=make_core(cfg,std::move(rs),{},std::make_unique<CPUWorker>(),{},hash,&err);
 auto add=[&](std::string id,int n){v1::EngineCoreRequest r{};r.request_id=id;r.prompt_token_ids.assign(n,101);
   r.has_sampling_params=true;r.sampling_params.has_max_tokens=true;r.sampling_params.max_tokens=50;
   require(core->add(r,&err)==Status::OK,"thread add");};
 add("live",128);core->start();
 {std::unique_lock<std::mutex> l(mu);if(!cv.wait_for(l,std::chrono::seconds(5),[&]{return parked;})){
   release=true;cv.notify_all();l.unlock();core->stop();throw std::runtime_error("decode gate");}}
 for(int i=0;i<8;i++)add("burst"+std::to_string(i),180000);
 {std::unique_lock<std::mutex> l(mu);release=true;cv.notify_all();cv.wait_for(l,std::chrono::seconds(5),[&]{return observed>=0;});}
 core->stop();require(observed==(fair?1:8),"threaded drain mismatch");require(core->fatal().empty(),"worker failed");
 std::cout<<"pass threaded async fair="<<fair<<" arrivals_before_next_step="<<observed<<"\n";
}
int main(){for(bool async:{false,true}){
 replay(false,async,Normal,8,180000);replay(true,async,Normal,8,180000);replay(true,async,Idle,8,180000);
 replay(true,async,Short,8,11467);replay(true,async,Control,5,180000);replay(true,async,Abort,5,180000);
 replay(true,async,Edge,3,65536);replay(true,async,Late,1,180000);replay(true,async,Noop,0,180000);}
 busy_thread(false);busy_thread(true);
}
