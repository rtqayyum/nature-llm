// Synthetic incident-message warning pilot. Units: km, hours, vehicles/lane.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>
#include <omp.h>

constexpr int sections = 5, cells = 25, minutes = 140, incident_start = 35;
constexpr double dt = 1.0 / 120.0; // 30 s on 1 km cells
using Trace = std::array<double, minutes>;

std::vector<int> onsets(const Trace &speed) {
    std::vector<int> found;
    for (int t = 10; t + 2 < minutes; ++t) {
        if (!found.empty() && t - found.back() < 60) continue;
        auto start = speed.begin() + t;
        if (*std::min_element(start-10, start+3) < 0) continue;
        if (speed[t-1] > 50 && *std::max_element(start-10, start) >= 70 &&
            *std::max_element(start, start+3) <= 50) found.push_back(t);
    }
    return found;
}

// Positive = minutes of lead, 0 = verified false, -1 = unverified, -2 = no bulletin.
int verdict(const Trace &s, const std::vector<int> &events, int issue) {
    for (int onset : events) if (onset >= issue+15 && onset <= issue+45) return onset-issue;
    return *std::min_element(s.begin()+issue+5, s.begin()+issue+48) < 0 ? -1 : 0;
}

std::string episode(int id, bool sensitivity) {
    const int regime = sensitivity ? (id-10000)%4 : 0;
    std::mt19937_64 rng(20261202ULL + static_cast<unsigned long long>(id));
    auto u = [&]() { return static_cast<double>(rng() >> 11) / 9007199254740992.0; };
    double vf = 95+15*u(), back = 12+10*u(), jam = 145, cap = vf*back*jam/(vf+back);
    double load = .42+.55*u();
    int cell = 10+int(10*u()), true_section = cell/5;
    bool serious = u()<.46;
    double remaining = serious ? .12+.53*u() : .48+.50*u();
    int duration = (regime & 1) ? 3+int(19*u()) : 5+int(71*u());
    bool has_message = u()<.81;
    bool reported_accident = u() < (serious ? .78 : .18);
    int delay = int(((regime & 2) ? 11 : 36)*u()), issue = incident_start+delay;
    int shift = u()<.15 ? (u()<.5 ? -1 : 1) : 0;
    int named = true_section+shift, upstream = named-1;
    double marker = std::max(0.0,std::min(4.999,cell%5+.5+(u()-.5)*1.8));
    bool choose_up = reported_accident && marker < 2.5;
    bool background = u()<.30;
    int background_cell = 5+int(15*u()), background_start = 20+int(41*u());
    double bg_remaining = .40+.40*u();
    int bg_duration = 10+int(41*u());
    std::array<int,sections> gap_start, gap_length;
    for (int s=0;s<sections;++s) {
        gap_start[s]=int(115*u());
        gap_length[s]=u()<.70 ? 5+int(46*u()) : 0;
    }
    std::array<double,cells> rho, supply, send;
    std::array<double,cells+1> flow;
    rho.fill(load*cap/vf);
    std::array<Trace,sections> truth{}, observed{};
    for (int m=0;m<minutes;++m) {
        std::array<double,sections> travel{};
        for (int half=0;half<2;++half) {
            for (int j=0;j<cells;++j) {
                double local = cap;
                if(j==cell && m>=incident_start && m<incident_start+duration) local=cap*remaining;
                if(background && j==background_cell && m>=background_start && m<background_start+bg_duration)
                    local=std::min(local,cap*bg_remaining);
                supply[j]=std::min(local,back*(jam-rho[j]));
                send[j]=std::min(local,vf*rho[j]);
            }
            flow[0]=std::min(load*cap,supply[0]);
            for(int j=1;j<cells;++j) flow[j]=std::min(send[j-1],supply[j]);
            flow[cells]=send[cells-1];
            for(int j=0;j<cells;++j) {
                double v=flow[j+1]/std::max(rho[j],1e-9);
                travel[j/5]+=.5/std::max(.1,v);
                rho[j]+=dt*(flow[j]-flow[j+1]);
            }
        }
        for(int s=0;s<sections;++s) {
            truth[s][m]=5.0/travel[s];
            observed[s][m]=(m>=gap_start[s] && m<gap_start[s]+gap_length[s]) ? -1 : truth[s][m];
        }
    }
    int physical=0, detected=0, valid=0, low=0, spell_minutes=0, spells=0;
    double speed_sum=0;
    std::array<std::vector<int>,sections> detected_events;
    for(int s=0;s<sections;++s) {
        physical+=onsets(truth[s]).size();
        detected_events[s]=onsets(observed[s]); detected+=detected_events[s].size();
        int run=0;
        for(int m=0;m<minutes;++m) {
            double v=observed[s][m];
            if(v>=0) {++valid; speed_sum+=v; if(v<=50) ++low;}
            if(v>=0 && v<=50) {++run; continue;}
            if(v>50 && run>=3 && m-run>0 && observed[s][m-run-1]>50) {
                ++spells; spell_minutes+=run;
            }
            run=0;
        }
    }
    int direct=has_message ? verdict(observed[named],detected_events[named],issue) : -2;
    int up=has_message ? verdict(observed[upstream],detected_events[upstream],issue) : -2;
    std::ostringstream row;
    row<<std::setprecision(12)<<id<<','<<int(has_message)<<','<<delay<<','<<load<<','<<remaining<<','<<back
       <<','<<shift<<','<<int(choose_up)<<','<<direct<<','<<up<<','<<physical<<','<<detected
       <<','<<valid<<','<<speed_sum<<','<<low<<','<<spells<<','<<spell_minutes<<','<<regime<<'\n';
    return row.str();
}

int main(int argc,char**argv) {
    if(argc!=4) {std::cerr<<"Usage: corridor EPISODES OUTPUT.csv pilot|sensitivity\n"; return 2;}
    std::string mode=argv[3];
    if(mode!="sensitivity" && mode!="pilot") return 2;
    bool sensitivity=mode=="sensitivity";
    int count=std::stoi(argv[1]);
    if(count<1 || count>(sensitivity ? 1000000 : 10000)) {std::cerr<<"Episodes must be 1..1000000\n";return 2;}
    std::ofstream out(argv[2]); out.exceptions(std::ios::badbit | std::ios::failbit);
    out<<"episode,bulletin,delay,demand_fraction,capacity_remaining,backward_wave_kmh,map_shift,choose_up,named,upstream,physical_onsets,observed_onsets,valid,speed_sum,low,spells,spell_minutes,regime\n";
    for(int offset=0;offset<count;offset+=512) {
        std::vector<std::string> rows(std::min(512,count-offset));
        #pragma omp parallel for schedule(static)
        for(int j=0;j<static_cast<int>(rows.size());++j) rows[j]=episode(offset+j+(sensitivity ? 10000 : 0), sensitivity);
        for(const auto& row: rows) out<<row;
    }
    out.close();
}
