#include "rank_scheduler.h"
#include <iostream>
#include <fstream>
#include <map>
#include <algorithm>
#include <cmath>
#include <stdexcept>
using namespace fpr;
struct In { int step,group,prefix,tail,out; };
int main(int argc,char** argv){
 if(argc!=2) return 2;
 std::ifstream in(argv[1]); std::vector<In> v; In x;
 while(in>>x.step>>x.group>>x.prefix>>x.tail>>x.out) v.push_back(x);
 if(!in.eof() || v.empty()) return 2;
 Geometry g; g.max_model_len=1048576;g.max_prefill_tokens_per_rank=8192;g.window_pool_bytes=600000000;g.state_pool_slots=320;
 SchedConfig c;c.async_mode=true; c.mixed_target_tokens=32768;c.mixed_target_fill=true;c.mixed_target_wait_s=0;c.cp_min=2048;c.backlog_drain_wait_s=10;c.mixed_target_full_wait_s=0;c.cp_force_min=16384;c.cp_force_decode_steps=0;c.cp_force_room_frac=1;c.cp_force_order="tiered";c.cp_force_srpt_min_left=131072;c.mixed_min_decode_steps=6;c.bucket_aware=true;c.cp_prefill=true;c.decode_buckets="4:8:16:32:48:64:96:112:128:160:192:224:256:320:384:512";
 auto kv=make_kv_manager(kv_geometry(g)); RankScheduler s(g, CostParams{}, c,kv.get());
 int done=0,steps=0,mixed=0; long long copied=0,rows=0,gens=0,expect=0;
 std::map<Rid,int> outputs,qnum; std::vector<int> long_wait,short_wait; std::vector<double> gaps; std::map<Rid,double> prev; double model_us=0; std::vector<long long> bursts;
 for(const auto& q:v) expect+=q.out;
 for(int t=0;t<20000 && done<int(v.size());++t){
  for(int j=0;j<int(v.size());++j){const auto& z=v[j];if(z.step!=t)continue;
   Request q{};q.rid=std::to_string(j);qnum[q.rid]=j;q.arrival=t*.025;q.sampling.max_tokens=z.out;
   q.prompt_ids.resize(z.prefix+z.tail);
   for(int i=0;i<int(q.prompt_ids.size());++i)q.prompt_ids[i]=(i<z.prefix?z.group:10000+j)*17+i%37;
   for(int b=0;b<int(q.prompt_ids.size())/64;++b)q.block_hashes.push_back({uint64_t((b+1)*64<=z.prefix?z.group:10000+j),uint64_t(b)});
   std::string why;if(s.add_request(q,&why)!=Status::OK)throw std::runtime_error(why);
  }
  if(t==101 && std::getenv("CANCEL_LEADER")){
    Rid id="1"; s.abort(id);expect-=v[1].out-outputs[id];++done;
  }
  auto p=s.schedule(t*(std::getenv("COARSE_CLOCK") ? 1.0 : .025)); if(!s.error().empty())throw std::runtime_error(s.error());
  model_us+=p.est_us; long long pr=0;bool dec=false;std::vector<std::pair<Rid,int32_t>> acc;
  for(auto&w:p.work){
   if(w.kind=="decode"){dec=true;int rem=v[qnum.at(w.rid)].out-outputs[w.rid];int n=std::min<int64_t>(std::min(3,rem),w.n);if(n<1)throw std::runtime_error("invalid decode");acc.emplace_back(w.rid,n);outputs[w.rid]+=n;gens+=n;if(v[qnum.at(w.rid)].out==260){if(prev.count(w.rid))gaps.push_back(model_us-prev[w.rid]);prev[w.rid]=model_us;}}
   else {if(t>=100)pr+=w.n;if(w.last_chunk && w.kind=="prefill"){gens++;outputs[w.rid]++;auto z=v[qnum.at(w.rid)];if(z.out==12)short_wait.push_back(t-z.step+1);if(z.out==16)long_wait.push_back(t-z.step+1);if(z.out==260)prev[w.rid]=model_us;}}
  }
  for(auto&o:p.copies)if(o.src_rank!=o.dst_rank)copied+=kv_geometry(g).spec(o.pool).bytes_per_page;
  if(t==101 && std::getenv("COARSE_CLOCK") && !s.reqs.at("2")->in_running) throw std::runtime_error("follower held after expiry");
  if(t==100 && std::getenv("CHECK_BYPASS") && !s.reqs.at(std::to_string(v.size()-1))->in_running) throw std::runtime_error("unrelated request blocked");
  if(pr && dec){++mixed;bursts.push_back(pr);}rows+=pr;steps+=!p.work.empty();
  done+=s.update(p,acc,t*.025).size();
  if(!s.error().empty()||!kv->last_error().empty())throw std::runtime_error(s.error()+kv->last_error());
 }
 if(done!=int(v.size())||gens!=expect||kv->check()!=Status::OK)throw std::runtime_error("incomplete or KV invariant");
 for(int j=0;j<int(v.size());++j)if(!(j==1 && std::getenv("CANCEL_LEADER")) && outputs[std::to_string(j)]!=v[j].out)throw std::runtime_error("per-request outputs");
 std::sort(gaps.begin(),gaps.end());std::sort(long_wait.begin(),long_wait.end());std::sort(short_wait.begin(),short_wait.end());std::sort(bursts.begin(),bursts.end());
 std::cout<<s.stat("prefix_followers")<<","<<done<<","<<gens<<","<<steps<<","<<mixed<<","<<rows<<","<<copied<<","<<(short_wait.empty()?0:short_wait[(size_t)ceil(.95*short_wait.size())-1])<<","<<(bursts.empty()?0:bursts.back())<<","<<(long_wait.empty()?0:long_wait[(size_t)ceil(.95*long_wait.size())-1])<<","<<(gaps.empty()?0:gaps[(size_t)ceil(.99*gaps.size())-1])<<","<<model_us<<"\n";
}
