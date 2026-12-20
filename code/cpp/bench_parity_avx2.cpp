// Exp 15A: Generalized C++ AVX2 Velocity Verlet Rollout Benchmark (Aspirin 21, Ac-Ala3-NHMe 42, AT-AT 60)
// Supports arbitrary A <= 64, per-molecule dt_fs, B=1 and B=64 (1T and 32T OpenMP), exact parity vs PyTorch.

#include <immintrin.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

static constexpr int MAX_A = 64;
static constexpr int MAX_A2 = MAX_A * MAX_A;

static inline float sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static inline float siluf(float x) { return x * sigmoidf(x); }

static inline float dot_avx2(const float* __restrict a, const float* __restrict b, int n) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 7 < n; i += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
    float res = _mm_cvtss_f32(s);
    for (; i < n; ++i) res += a[i] * b[i];
    return res;
}

static inline void matvec_avx2(const float* __restrict W, const float* __restrict b,
                               const float* __restrict x, float* __restrict y, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        float v = dot_avx2(W + (size_t)r * cols, x, cols);
        if (b) v += b[r];
        y[r] = v;
    }
}

static inline void quat_boris_inplace(float* q4, float tx, float ty, float tz) {
    float t2 = tx*tx + ty*ty + tz*tz;
    float inv = 1.0f / (1.0f + t2);
    float a = (1.0f - t2) * inv, b = 2.0f * inv;
    float uw = a*a - b*b*t2, sv = 2.0f * a * b;
    float ux = sv*tx, uy = sv*ty, uz = sv*tz;
    float hw = q4[0], hx = q4[1], hy = q4[2], hz = q4[3];
    q4[0] = uw*hw - ux*hx - uy*hy - uz*hz;
    q4[1] = uw*hx + ux*hw + uy*hz - uz*hy;
    q4[2] = uw*hy - ux*hz + uy*hw + uz*hx;
    q4[3] = uw*hz + ux*hy - uy*hx + uz*hw;
}

static inline void dirac_swap_u(const float* u_in, float s0, float s1, float* u_out) {
    float s0_2 = s0*s0, inv0 = 1.0f/(1.0f+s0_2), c0 = (1.0f-s0_2)*inv0, x0 = 2.0f*s0*inv0;
    float s1_2 = s1*s1, inv1 = 1.0f/(1.0f+s1_2), c1 = (1.0f-s1_2)*inv1, x1 = 2.0f*s1*inv1;
    for (int k = 0; k < 4; ++k) {
        u_out[k]    =  c0*u_in[k]   + x0*u_in[4+k];
        u_out[4+k]  = -x0*u_in[k]   + c0*u_in[4+k];
        u_out[8+k]  =  c1*u_in[8+k] + x1*u_in[12+k];
        u_out[12+k] = -x1*u_in[8+k] + c1*u_in[12+k];
    }
}

static void read_vec(std::ifstream& ifs, std::vector<float>& v, size_t n) {
    v.resize(n);
    ifs.read(reinterpret_cast<char*>(v.data()), n * sizeof(float));
}

struct MDBundle {
    int32_t A, n_groups;
    float dt_fs;
    std::vector<float> masses, z_oh, log_m, deg, is_bond, is_13, is_nb, d_med;
    std::vector<float> k_mat, r0_mat;
    float damp;
    std::vector<float> R0, V0, R_ref_l256, R_ref_m256;
    std::vector<float> enc_w, ee_w1, ee_b1, ee_w2, ee_b2;
    std::vector<float> Wext, Wo, Wqkv, M_gu, M_w2;
    float eta_B1[16], eta_B2[16], au1[16], au2[16];
    float rate1_K[8], rate2_K[8], au1_Mu[2], au2_Mu[2];
    float gamma_H[8], mu[8], wB1[8], wB2[8], ws1[2], ws2[2];
    float b_B1[16], b_u1[16], b_B2[16], b_u2[16];
    float w_alf[8], wB_ext[8], ws_ext[2];
    float c_q, c_s;
    std::vector<float> fh_node_w, fh_w1, fh_b1, fh_w2, fh_b2;
    float fh_gain, fh_amax;
};

struct alignas(32) Workspace {
    float nf[MAX_A * 12];
    float ea[MAX_A2 * 16];
    float dmat[MAX_A2];
    float u_cur[MAX_A * 32], ext_E[MAX_A * 32], ext_t[MAX_A * 24], ext_s[MAX_A * 2];
    float Q[2 * MAX_A * 16], Km[2 * MAX_A * 16], Vm[2 * MAX_A * 16];
    float P[2 * MAX_A2], Om[2 * MAX_A2], eb[2 * MAX_A2];
    float a_o[MAX_A * 32], ebs1[MAX_A * 58], h_mid[MAX_A * 32], A_mid[MAX_A * 16], ebs2[MAX_A * 58];
    float Bc[MAX_A * 16], um[MAX_A * 16], Br[MAX_A * 16], Ac[MAX_A * 16];
    float zp[MAX_A * 16], Fr[MAX_A * 3];
    float h[MAX_A * 32], I0[8], a[MAX_A * 3], an[MAX_A * 3], Ve[MAX_A * 3];
};

static bool load_bundle(const char* path, MDBundle& m) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    ifs.read(reinterpret_cast<char*>(&m.A), 4);
    ifs.read(reinterpret_cast<char*>(&m.n_groups), 4);
    ifs.read(reinterpret_cast<char*>(&m.dt_fs), 4);
    if (m.A > MAX_A) return false;
    int A = m.A, A2 = A * A;
    read_vec(ifs, m.masses, A);
    read_vec(ifs, m.z_oh, A * 4);
    read_vec(ifs, m.log_m, A);
    read_vec(ifs, m.deg, A);
    read_vec(ifs, m.is_bond, A2);
    read_vec(ifs, m.is_13, A2);
    read_vec(ifs, m.is_nb, A2);
    read_vec(ifs, m.d_med, A2);
    read_vec(ifs, m.k_mat, A2);
    read_vec(ifs, m.r0_mat, A2);
    ifs.read(reinterpret_cast<char*>(&m.damp), 4);
    read_vec(ifs, m.R0, A * 3);
    read_vec(ifs, m.V0, A * 3);
    read_vec(ifs, m.R_ref_l256, A * 3);
    read_vec(ifs, m.R_ref_m256, A * 3);

    read_vec(ifs, m.enc_w, 32 * 12);
    read_vec(ifs, m.ee_w1, 24 * 16); read_vec(ifs, m.ee_b1, 24);
    read_vec(ifs, m.ee_w2, 2 * 24);  read_vec(ifs, m.ee_b2, 2);
    read_vec(ifs, m.Wext, 58 * 32);
    read_vec(ifs, m.Wo, 58 * 32);
    read_vec(ifs, m.Wqkv, 96 * 32);
    read_vec(ifs, m.M_gu, 896 * 48);
    read_vec(ifs, m.M_w2, 58 * 448);
    ifs.read(reinterpret_cast<char*>(m.eta_B1), 16*4);
    ifs.read(reinterpret_cast<char*>(m.eta_B2), 16*4);
    ifs.read(reinterpret_cast<char*>(m.au1), 16*4);
    ifs.read(reinterpret_cast<char*>(m.au2), 16*4);
    ifs.read(reinterpret_cast<char*>(m.rate1_K), 8*4);
    ifs.read(reinterpret_cast<char*>(m.rate2_K), 8*4);
    ifs.read(reinterpret_cast<char*>(m.au1_Mu), 2*4);
    ifs.read(reinterpret_cast<char*>(m.au2_Mu), 2*4);
    ifs.read(reinterpret_cast<char*>(m.gamma_H), 8*4);
    ifs.read(reinterpret_cast<char*>(m.mu), 8*4);
    ifs.read(reinterpret_cast<char*>(m.wB1), 8*4);
    ifs.read(reinterpret_cast<char*>(m.wB2), 8*4);
    ifs.read(reinterpret_cast<char*>(m.ws1), 2*4);
    ifs.read(reinterpret_cast<char*>(m.ws2), 2*4);
    ifs.read(reinterpret_cast<char*>(m.b_B1), 16*4);
    ifs.read(reinterpret_cast<char*>(m.b_u1), 16*4);
    ifs.read(reinterpret_cast<char*>(m.b_B2), 16*4);
    ifs.read(reinterpret_cast<char*>(m.b_u2), 16*4);
    ifs.read(reinterpret_cast<char*>(m.w_alf), 8*4);
    ifs.read(reinterpret_cast<char*>(m.wB_ext), 8*4);
    ifs.read(reinterpret_cast<char*>(m.ws_ext), 2*4);
    ifs.read(reinterpret_cast<char*>(&m.c_q), 4);
    ifs.read(reinterpret_cast<char*>(&m.c_s), 4);
    read_vec(ifs, m.fh_node_w, 16 * 32);
    read_vec(ifs, m.fh_w1, 24 * 48); read_vec(ifs, m.fh_b1, 24);
    read_vec(ifs, m.fh_w2, 24);      read_vec(ifs, m.fh_b2, 1);
    ifs.read(reinterpret_cast<char*>(&m.fh_gain), 4);
    ifs.read(reinterpret_cast<char*>(&m.fh_amax), 4);
    return true;
}

static void law0_accel(const MDBundle& m, const float* R, const float* V, float* a_out, float* F_tmp) {
    const int A = m.A;
    std::memset(F_tmp, 0, A * 3 * sizeof(float));
    for (int i = 0; i < A; ++i) {
        const float xi=R[3*i], yi=R[3*i+1], zi=R[3*i+2];
        for (int j = i + 1; j < A; ++j) {
            const int idx = i * A + j;
            const float dx=xi-R[3*j], dy=yi-R[3*j+1], dz=zi-R[3*j+2];
            const float d = std::sqrt(dx*dx + dy*dy + dz*dz + 1e-8f);
            const float f = -m.k_mat[idx] * (d - m.r0_mat[idx]) / (d + 1e-8f);
            const float fx=f*dx, fy=f*dy, fz=f*dz;
            F_tmp[3*i]+=fx; F_tmp[3*i+1]+=fy; F_tmp[3*i+2]+=fz;
            F_tmp[3*j]-=fx; F_tmp[3*j+1]-=fy; F_tmp[3*j+2]-=fz;
        }
    }
    for (int i = 0; i < A; ++i) {
        float invm = 1.0f / m.masses[i];
        a_out[3*i]   = F_tmp[3*i]*invm   - m.damp*V[3*i];
        a_out[3*i+1] = F_tmp[3*i+1]*invm - m.damp*V[3*i+1];
        a_out[3*i+2] = F_tmp[3*i+2]*invm - m.damp*V[3*i+2];
    }
}

static void rollout_law0(const MDBundle& m, int T, float* R_out, float* V_out, Workspace& ws) {
    const int A = m.A;
    const float DT = m.dt_fs, DT2H = 0.5f * DT * DT, DTH = 0.5f * DT;
    std::memcpy(R_out, m.R0.data(), A * 3 * 4);
    std::memcpy(V_out, m.V0.data(), A * 3 * 4);
    law0_accel(m, R_out, V_out, ws.a, ws.Fr);
    for (int step = 0; step < T; ++step) {
        for (int k = 0; k < A * 3; ++k) {
            R_out[k] += V_out[k] * DT + ws.a[k] * DT2H;
            ws.Ve[k] = V_out[k] + ws.a[k] * DT;
        }
        law0_accel(m, R_out, ws.Ve, ws.an, ws.Fr);
        for (int k = 0; k < A * 3; ++k) {
            V_out[k] += (ws.a[k] + ws.an[k]) * DTH;
            ws.a[k] = ws.an[k];
        }
    }
}

static void build_md_feats_cpu(const MDBundle& m, const float* R, const float* V, Workspace& ws) {
    const int A = m.A;
    constexpr float KCAL_CONV = 4.184e-4f;
    float msum = 0, cx = 0, cy = 0, cz = 0;
    for (int i = 0; i < A; ++i) {
        float mi = m.masses[i]; msum += mi;
        cx += mi * R[3*i]; cy += mi * R[3*i+1]; cz += mi * R[3*i+2];
    }
    cx /= msum; cy /= msum; cz /= msum;
    for (int i = 0; i < A; ++i) {
        for (int j = 0; j < A; ++j) {
            float dx=R[3*i]-R[3*j], dy=R[3*i+1]-R[3*j+1], dz=R[3*i+2]-R[3*j+2];
            ws.dmat[i*A+j] = std::sqrt(dx*dx + dy*dy + dz*dz + 1e-8f);
        }
    }
    for (int i = 0; i < A; ++i) {
        float rx=R[3*i]-cx, ry=R[3*i+1]-cy, rz=R[3*i+2]-cz;
        float vx=V[3*i], vy=V[3*i+1], vz=V[3*i+2];
        float rd = std::sqrt(rx*rx+ry*ry+rz*rz+1e-8f);
        float v2 = vx*vx+vy*vy+vz*vz;
        float vs = std::sqrt(v2+1e-8f);
        float rv = (rx*vx+ry*vy+rz*vz) / (rd*vs + 1e-6f);
        float ke = 0.5f * m.masses[i] * v2 / KCAL_CONV;
        float bsum = 0, bcnt = 0, invd = 0;
        for (int j = 0; j < A; ++j) {
            float dij = ws.dmat[i*A+j];
            if (m.is_bond[i*A+j] > 0.5f) { bsum += (dij - m.d_med[i*A+j]); bcnt += 1.0f; }
            if (j != i) invd += 1.0f / (dij + 0.5f);
        }
        float bs = bsum / std::max(1.0f, bcnt);
        invd /= (float)(A - 1);
        float* f = ws.nf + i * 12;
        f[0]=m.z_oh[4*i]; f[1]=m.z_oh[4*i+1]; f[2]=m.z_oh[4*i+2]; f[3]=m.z_oh[4*i+3];
        f[4]=m.log_m[i]; f[5]=m.deg[i]*0.25f;
        f[6]=std::tanh(rd/3.0f); f[7]=std::tanh(vs/0.04f); f[8]=rv;
        f[9]=std::tanh(ke/5.0f); f[10]=std::tanh(bs/0.15f); f[11]=invd;
    }
    for (int i = 0; i < A; ++i) {
        for (int j = 0; j < A; ++j) {
            int idx = i*A+j;
            float dx=R[3*i]-R[3*j], dy=R[3*i+1]-R[3*j+1], dz=R[3*i+2]-R[3*j+2];
            float d = ws.dmat[idx];
            float inv_d = 1.0f / (d + 1e-8f);
            float dvx=V[3*i]-V[3*j], dvy=V[3*i+1]-V[3*j+1], dvz=V[3*i+2]-V[3*j+2];
            float dv_rad = (dvx*dx + dvy*dy + dvz*dz) * inv_d;
            float dv_norm = std::sqrt(dvx*dvx + dvy*dvy + dvz*dvz + 1e-8f);
            float dd = d - m.d_med[idx];
            float* e = ws.ea + idx * 16;
            e[0]=m.is_bond[idx]; e[1]=m.is_13[idx]; e[2]=m.is_nb[idx];
            e[3]=std::tanh(dd/0.25f);
            e[4]=std::tanh(dd/(m.d_med[idx]+0.2f)*3.0f);
            e[5]=std::tanh(d/4.0f);
            e[6]=std::exp(-((d-1.2f)*(d-1.2f))/0.3f);
            e[7]=std::exp(-((d-2.2f)*(d-2.2f))/0.6f);
            e[8]=std::exp(-((d-3.6f)*(d-3.6f))/1.5f);
            e[9]=1.0f/(d*d+0.5f);
            e[10]=std::tanh(dv_rad/0.04f);
            e[11]=std::tanh(dv_norm/0.05f);
            for (int c = 0; c < 4; ++c) e[12+c] = m.z_oh[4*i+c] + m.z_oh[4*j+c];
        }
    }
}

static void step_accel_mink(const MDBundle& m, const float* R, const float* V,
                            const float* I0, float* h, float* a_out, Workspace& ws) {
    const int A = m.A, A2 = A * A;
    constexpr int H = 2, DH = 16, K = 8, KH = 4, MU = 2, HFF = 448;
    const float inv_cq = 1.0f / m.c_q, inv_cs = 1.0f / m.c_s, inv_sdh = 1.0f / 4.0f, eps = 1e-6f;

    build_md_feats_cpu(m, R, V, ws);
    for (int i = 0; i < A; ++i) {
        matvec_avx2(m.enc_w.data(), nullptr, ws.nf+i*12, ws.u_cur+i*32, 32, 12);
        float ext[58]; matvec_avx2(m.Wext.data(), nullptr, ws.u_cur+i*32, ext, 58, 32);
        std::memcpy(ws.ext_E+i*32, ext, 32*4);
        for (int k=0;k<K;++k){float w=m.wB_ext[k]; ws.ext_t[i*24+3*k]=w*std::tanh(ext[32+3*k]); ws.ext_t[i*24+3*k+1]=w*std::tanh(ext[32+3*k+1]); ws.ext_t[i*24+3*k+2]=w*std::tanh(ext[32+3*k+2]);}
        for (int u=0;u<MU;++u) ws.ext_s[i*2+u]=m.ws_ext[u]*std::tanh(ext[56+u]);
        float qkv[96]; matvec_avx2(m.Wqkv.data(), nullptr, h+i*32, qkv, 96, 32);
        for (int hd=0;hd<H;++hd) for (int j=0;j<DH;++j) {
            ws.Q[(hd*A+i)*DH+j]=m.c_q*std::tanh(qkv[hd*DH+j]*inv_cq);
            ws.Km[(hd*A+i)*DH+j]=m.c_q*std::tanh(qkv[32+hd*DH+j]*inv_cq);
            ws.Vm[(hd*A+i)*DH+j]=qkv[64+hd*DH+j];
        }
    }
    for (int idx = 0; idx < A2; ++idx) {
        float hid[24]; matvec_avx2(m.ee_w1.data(), m.ee_b1.data(), ws.ea+idx*16, hid, 24, 16);
        for (int j=0;j<24;++j) hid[j]=siluf(hid[j]);
        float o[2]; matvec_avx2(m.ee_w2.data(), m.ee_b2.data(), hid, o, 2, 24);
        ws.eb[idx]=o[0]; ws.eb[A2+idx]=o[1];
    }
    std::memset(ws.a_o, 0, A*32*4);
    for (int hd=0;hd<H;++hd) {
        float* Ph=ws.P+hd*A2; float* Oh=ws.Om+hd*A2; float* eh=ws.eb+hd*A2;
        for (int i=0;i<A;++i) {
            float mx=-1e30f;
            for (int j=0;j<A;++j){float sc=dot_avx2(ws.Q+(hd*A+i)*DH,ws.Km+(hd*A+j)*DH,DH)*inv_sdh+eh[i*A+j]; Ph[i*A+j]=sc; if(sc>mx)mx=sc;}
            float s=0; for(int j=0;j<A;++j){float e=std::exp(Ph[i*A+j]-mx); Ph[i*A+j]=e; s+=e;}
            float inv=1.0f/s; for(int j=0;j<A;++j) Ph[i*A+j]*=inv;
        }
        float cs[MAX_A]={0}; for(int i=0;i<A;++i) for(int j=0;j<A;++j) cs[j]+=Ph[i*A+j];
        for(int i=0;i<A;++i) for(int j=0;j<A;++j) Oh[i*A+j]=0.5f*(Ph[i*A+j]/(1.0f+cs[j])-Ph[j*A+i]/(1.0f+cs[i]));
        for(int i=0;i<A;++i){float* ao=ws.a_o+i*32+hd*DH; for(int j=0;j<A;++j){float p=Ph[i*A+j]; const float* Vj=ws.Vm+(hd*A+j)*DH; for(int c=0;c<DH;++c) ao[c]+=p*Vj[c];}}
    }
    float sc1[8];
    for (int i=0;i<A;++i) {
        matvec_avx2(m.Wo.data(), nullptr, ws.a_o+i*32, ws.ebs1+i*58, 58, 32);
        float hr[32]; std::memcpy(hr, h+i*32, 32*4);
        for (int k=0;k<K;++k){float st=0.25f*m.rate1_K[k]*m.wB1[k]; quat_boris_inplace(hr+4*k, st*std::tanh(ws.ebs1[i*58+32+3*k])+ws.ext_t[i*24+3*k], st*std::tanh(ws.ebs1[i*58+33+3*k])+ws.ext_t[i*24+3*k+1], st*std::tanh(ws.ebs1[i*58+34+3*k])+ws.ext_t[i*24+3*k+2]);}
        std::memcpy(ws.Br+i*16, hr, 16*4);
        dirac_swap_u(hr+16, 0.5f*m.au1_Mu[0]*m.ws1[0]*std::tanh(ws.ebs1[i*58+56])+ws.ext_s[i*2], 0.5f*m.au1_Mu[1]*m.ws1[1]*std::tanh(ws.ebs1[i*58+57])+ws.ext_s[i*2+1], ws.um+i*16);
    }
    for (int i=0;i<A;++i) for(int k=0;k<K;++k){const float* Oh=ws.Om+(k/KH)*A2+i*A; float a0=0,a1=0; for(int j=0;j<A;++j){a0+=Oh[j]*ws.Br[j*16+2*k+1]; a1-=Oh[j]*ws.Br[j*16+2*k];}
        for(int c=0;c<2;++c){int idx=2*k+c; float bt=m.c_s*std::tanh((ws.ebs1[i*58+idx]+m.b_B1[idx]*ws.ext_E[i*32+idx])*inv_cs)+m.mu[k]*(c==0?a0:a1); ws.Bc[i*16+idx]=(1.0f-m.eta_B1[idx])*ws.Br[i*16+idx]+m.eta_B1[idx]*bt;}}
    for (int i=0;i<A;++i) for(int k=0;k<K;++k){const float* Oh=ws.Om+(k/KH)*A2+i*A; float a0=0,a1=0; for(int j=0;j<A;++j){a0+=Oh[j]*ws.Bc[j*16+2*k+1]; a1-=Oh[j]*ws.Bc[j*16+2*k];} ws.Ac[i*16+2*k]=a0; ws.Ac[i*16+2*k+1]=a1;}
    for (int k=0;k<K;++k){float ic=0; for(int i=0;i<A;++i){float b0=ws.Bc[i*16+2*k],b1=ws.Bc[i*16+2*k+1],a0=ws.Ac[i*16+2*k],a1=ws.Ac[i*16+2*k+1]; ic+=(b0*b0+b1*b1)+m.gamma_H[k]*(b0*a0+b1*a1);} sc1[k]=std::sqrt((I0[k]+eps)/(0.5f*ic/(float)A+eps));}
    for (int i=0;i<A;++i) for(int k=0;k<K;++k){float s=sc1[k]; ws.h_mid[i*32+2*k]=s*ws.Bc[i*16+2*k]; ws.h_mid[i*32+2*k+1]=s*ws.Bc[i*16+2*k+1]; ws.A_mid[i*16+2*k]=s*ws.Ac[i*16+2*k]; ws.A_mid[i*16+2*k+1]=s*ws.Ac[i*16+2*k+1];
        for(int c=0;c<2;++c){int idx=2*k+c; float ud=m.c_s*std::tanh((ws.ebs1[i*58+16+idx]+m.b_u1[idx]*ws.ext_E[i*32+16+idx])*inv_cs)-m.w_alf[k]*ws.A_mid[i*16+idx]; ws.h_mid[i*32+16+idx]=(1.0f-m.au1[idx])*ws.um[i*16+idx]+m.au1[idx]*ud;}}
    for (int i=0;i<A;++i){float gi[48],gu[896],mh[448]; std::memcpy(gi,ws.h_mid+i*32,32*4); std::memcpy(gi+32,ws.A_mid+i*16,16*4); matvec_avx2(m.M_gu.data(),nullptr,gi,gu,896,48);
        for(int j=0;j<HFF;++j) mh[j]=siluf(2.0f*std::tanh(0.5f*gu[j]))*gu[HFF+j]; matvec_avx2(m.M_w2.data(),nullptr,mh,ws.ebs2+i*58,58,448);}
    for (int i=0;i<A;++i){float hr[32]; std::memcpy(hr,ws.h_mid+i*32,32*4);
        for(int k=0;k<K;++k){float st=0.25f*m.rate2_K[k]*m.wB2[k]; quat_boris_inplace(hr+4*k, st*std::tanh(ws.ebs2[i*58+32+3*k]), st*std::tanh(ws.ebs2[i*58+33+3*k]), st*std::tanh(ws.ebs2[i*58+34+3*k]));}
        dirac_swap_u(hr+16, 0.5f*m.au2_Mu[0]*m.ws2[0]*std::tanh(ws.ebs2[i*58+56]), 0.5f*m.au2_Mu[1]*m.ws2[1]*std::tanh(ws.ebs2[i*58+57]), ws.um+i*16);
        for(int idx=0;idx<16;++idx){float bt=m.c_s*std::tanh((ws.ebs2[i*58+idx]+m.b_B2[idx]*ws.ext_E[i*32+idx])*inv_cs); ws.Bc[i*16+idx]=(1.0f-m.eta_B2[idx])*hr[idx]+m.eta_B2[idx]*bt;}}
    for (int i=0;i<A;++i) for(int k=0;k<K;++k){const float* Oh=ws.Om+(k/KH)*A2+i*A; float a0=0,a1=0; for(int j=0;j<A;++j){a0+=Oh[j]*ws.Bc[j*16+2*k+1]; a1-=Oh[j]*ws.Bc[j*16+2*k];} ws.Ac[i*16+2*k]=a0; ws.Ac[i*16+2*k+1]=a1;}
    for (int k=0;k<K;++k){float ic=0; for(int i=0;i<A;++i){float b0=ws.Bc[i*16+2*k],b1=ws.Bc[i*16+2*k+1],a0=ws.Ac[i*16+2*k],a1=ws.Ac[i*16+2*k+1]; ic+=(b0*b0+b1*b1)+m.gamma_H[k]*(b0*a0+b1*a1);} sc1[k]=std::sqrt((I0[k]+eps)/(0.5f*ic/(float)A+eps));}
    for (int i=0;i<A;++i) for(int k=0;k<K;++k){float s=sc1[k]; h[i*32+2*k]=s*ws.Bc[i*16+2*k]; h[i*32+2*k+1]=s*ws.Bc[i*16+2*k+1];
        for(int c=0;c<2;++c){int idx=2*k+c; float ud=m.c_s*std::tanh((0.5f*ws.um[i*16+idx]+ws.ebs2[i*58+16+idx]+m.b_u2[idx]*ws.ext_E[i*32+16+idx])*inv_cs); h[i*32+16+idx]=(1.0f-m.au2[idx])*ws.um[i*16+idx]+m.au2[idx]*ud;}}

    law0_accel(m, R, V, a_out, ws.Fr);
    std::memset(ws.Fr, 0, A * 3 * sizeof(float));
    for (int i=0;i<A;++i) matvec_avx2(m.fh_node_w.data(), nullptr, h+i*32, ws.zp+i*16, 16, 32);
    for (int i=0;i<A;++i) for (int j=i+1;j<A;++j) {
        float pi[48];
        for(int c=0;c<16;++c){pi[c]=ws.zp[i*16+c]+ws.zp[j*16+c]; pi[16+c]=ws.zp[i*16+c]*ws.zp[j*16+c];}
        std::memcpy(pi+32, ws.ea+(i*A+j)*16, 16*4);
        float hid[24]; matvec_avx2(m.fh_w1.data(), m.fh_b1.data(), pi, hid, 24, 48);
        for(int c=0;c<24;++c) hid[c]=siluf(hid[c]);
        float fv = m.fh_gain * (dot_avx2(m.fh_w2.data(), hid, 24) + m.fh_b2[0]);
        float dx=R[3*i]-R[3*j], dy=R[3*i+1]-R[3*j+1], dz=R[3*i+2]-R[3*j+2];
        float inv_d = 1.0f / (std::sqrt(dx*dx+dy*dy+dz*dz+1e-8f) + 1e-8f);
        float fx=fv*dx*inv_d, fy=fv*dy*inv_d, fz=fv*dz*inv_d;
        ws.Fr[3*i]+=fx; ws.Fr[3*i+1]+=fy; ws.Fr[3*i+2]+=fz; ws.Fr[3*j]-=fx; ws.Fr[3*j+1]-=fy; ws.Fr[3*j+2]-=fz;
    }
    for (int i=0;i<A;++i){
        float invm = 1.0f / m.masses[i];
        float ax=ws.Fr[3*i]*invm, ay=ws.Fr[3*i+1]*invm, az=ws.Fr[3*i+2]*invm;
        float an = std::sqrt(ax*ax+ay*ay+az*az+1e-10f);
        float sc = m.fh_amax * std::tanh(an / m.fh_amax) / an;
        a_out[3*i] += sc*ax; a_out[3*i+1] += sc*ay; a_out[3*i+2] += sc*az;
    }
}


static void init_mink_state(const MDBundle& m, float* R_out, float* V_out, Workspace& ws) {
    const int A = m.A;
    std::memcpy(R_out, m.R0.data(), A * 3 * sizeof(float));
    std::memcpy(V_out, m.V0.data(), A * 3 * sizeof(float));
    build_md_feats_cpu(m, R_out, V_out, ws);
    for (int i = 0; i < A; ++i)
        matvec_avx2(m.enc_w.data(), nullptr, ws.nf + i * 12, ws.h + i * 32, 32, 12);
    for (int k = 0; k < 8; ++k) {
        float ac = 0;
        for (int i = 0; i < A; ++i) {
            float b0 = ws.h[i * 32 + 2 * k], b1 = ws.h[i * 32 + 2 * k + 1];
            ac += b0 * b0 + b1 * b1;
        }
        ws.I0[k] = 0.5f * ac / (float)A;
    }
    step_accel_mink(m, R_out, V_out, ws.I0, ws.h, ws.a, ws);
}

static void step_mink_verlet_N(const MDBundle& m, int T, float* R_out, float* V_out, Workspace& ws) {
    const int A = m.A;
    const float DT = m.dt_fs, DT2H = 0.5f * DT * DT, DTH = 0.5f * DT;
    for (int step = 0; step < T; ++step) {
        for (int k = 0; k < A * 3; ++k) {
            R_out[k] += V_out[k] * DT + ws.a[k] * DT2H;
            ws.Ve[k] = V_out[k] + ws.a[k] * DT;
        }
        step_accel_mink(m, R_out, ws.Ve, ws.I0, ws.h, ws.an, ws);
        for (int k = 0; k < A * 3; ++k) {
            V_out[k] += (ws.a[k] + ws.an[k]) * DTH;
            ws.a[k] = ws.an[k];
        }
    }
}

static void rollout_mink(const MDBundle& m, int T, float* R_out, float* V_out, Workspace& ws) {
    init_mink_state(m, R_out, V_out, ws);
    step_mink_verlet_N(m, T, R_out, V_out, ws);
}

static void dump_parity_trace(const MDBundle& m, const char* dump_path, Workspace& ws) {
    const int A = m.A;
    const int A3 = A * 3;
    const float DT = m.dt_fs, DT2H = 0.5f * DT * DT, DTH = 0.5f * DT;
    const int32_t horizons[5] = {1, 4, 16, 64, 256};

    std::vector<float> a_law0_t0(A3), a_mink_t0(A3), a_mink_t1(A3);
    std::vector<std::vector<float>> R_l(5, std::vector<float>(A3)), V_l(5, std::vector<float>(A3));
    std::vector<std::vector<float>> R_m(5, std::vector<float>(A3)), V_m(5, std::vector<float>(A3));

    // Law0 trace
    std::vector<float> R(A3), V(A3);
    std::memcpy(R.data(), m.R0.data(), A3 * sizeof(float));
    std::memcpy(V.data(), m.V0.data(), A3 * sizeof(float));
    law0_accel(m, R.data(), V.data(), ws.a, ws.Fr);
    std::memcpy(a_law0_t0.data(), ws.a, A3 * sizeof(float));
    for (int step = 1; step <= 256; ++step) {
        for (int k = 0; k < A3; ++k) {
            R[k] += V[k] * DT + ws.a[k] * DT2H;
            ws.Ve[k] = V[k] + ws.a[k] * DT;
        }
        law0_accel(m, R.data(), ws.Ve, ws.an, ws.Fr);
        for (int k = 0; k < A3; ++k) {
            V[k] += (ws.a[k] + ws.an[k]) * DTH;
            ws.a[k] = ws.an[k];
        }
        for (int hi = 0; hi < 5; ++hi) {
            if (step == horizons[hi]) {
                std::memcpy(R_l[hi].data(), R.data(), A3 * sizeof(float));
                std::memcpy(V_l[hi].data(), V.data(), A3 * sizeof(float));
            }
        }
    }

    // Mink16k trace
    init_mink_state(m, R.data(), V.data(), ws);
    std::memcpy(a_mink_t0.data(), ws.a, A3 * sizeof(float));
    for (int step = 1; step <= 256; ++step) {
        for (int k = 0; k < A3; ++k) {
            R[k] += V[k] * DT + ws.a[k] * DT2H;
            ws.Ve[k] = V[k] + ws.a[k] * DT;
        }
        step_accel_mink(m, R.data(), ws.Ve, ws.I0, ws.h, ws.an, ws);
        if (step == 1) {
            std::memcpy(a_mink_t1.data(), ws.an, A3 * sizeof(float));
        }
        for (int k = 0; k < A3; ++k) {
            V[k] += (ws.a[k] + ws.an[k]) * DTH;
            ws.a[k] = ws.an[k];
        }
        for (int hi = 0; hi < 5; ++hi) {
            if (step == horizons[hi]) {
                std::memcpy(R_m[hi].data(), R.data(), A3 * sizeof(float));
                std::memcpy(V_m[hi].data(), V.data(), A3 * sizeof(float));
            }
        }
    }

    std::ofstream ofs(dump_path, std::ios::binary);
    int32_t nh = 5;
    ofs.write(reinterpret_cast<const char*>(&m.A), 4);
    ofs.write(reinterpret_cast<const char*>(&nh), 4);
    ofs.write(reinterpret_cast<const char*>(horizons), 5 * 4);
    ofs.write(reinterpret_cast<const char*>(a_law0_t0.data()), A3 * 4);
    ofs.write(reinterpret_cast<const char*>(a_mink_t0.data()), A3 * 4);
    ofs.write(reinterpret_cast<const char*>(a_mink_t1.data()), A3 * 4);
    for (int hi = 0; hi < 5; ++hi) {
        ofs.write(reinterpret_cast<const char*>(R_l[hi].data()), A3 * 4);
        ofs.write(reinterpret_cast<const char*>(V_l[hi].data()), A3 * 4);
        ofs.write(reinterpret_cast<const char*>(R_m[hi].data()), A3 * 4);
        ofs.write(reinterpret_cast<const char*>(V_m[hi].data()), A3 * 4);
    }
}

static double approx_flops_per_step(int A) {
    double A2 = (double)A * A;
    double n_pairs = A * (A - 1) / 2.0;
    double enc = 2.0 * A * 32 * 12;
    double wext = 2.0 * A * 58 * 32;
    double wqkv = 2.0 * A * 96 * 32;
    double ee = 2.0 * A2 * (24 * 16 + 2 * 24);
    double attn = 2.0 * 2 * (A2 * 16 + A2 * 16);
    double wo = 2.0 * A * 58 * 32;
    double ffn = 2.0 * A * (896 * 48 + 58 * 448);
    double fh = 2.0 * A * 16 * 32 + 2.0 * n_pairs * (24 * 48 + 24);
    double law0 = n_pairs * 20.0;
    return enc + wext + wqkv + ee + attn + wo + ffn + fh + law0;
}

static void print_stats_json(const char* key, int B, int nth, const std::vector<double>& vals, bool comma) {
    std::vector<double> s = vals;
    std::sort(s.begin(), s.end());
    int n = (int)s.size();
    double med = s[n / 2];
    double q25 = s[n / 4];
    double q75 = s[(3 * n) / 4];
    double iqr = q75 - q25;
    double us_traj = med / (double)B;
    double sps = (double)B * 1e6 / med;
    std::cout << "  \"" << key << "\": {"
              << "\"B\": " << B << ", \"threads\": " << nth
              << ", \"n_trials\": " << n
              << ", \"us_per_batch_step_median\": " << std::fixed << std::setprecision(3) << med
              << ", \"us_per_batch_step_q25\": " << q25
              << ", \"us_per_batch_step_q75\": " << q75
              << ", \"us_per_batch_step_iqr\": " << iqr
              << ", \"us_per_traj_step_median\": " << us_traj
              << ", \"traj_steps_per_sec_median\": " << std::setprecision(1) << sps
              << ", \"trials_us\": [";
    std::cout << std::setprecision(3);
    for (int i = 0; i < n; ++i) {
        if (i) std::cout << ", ";
        std::cout << vals[i];
    }
    std::cout << "]}" << (comma ? "," : "") << "\n";
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <bundle.bin> [n_threads=32] [--dump out.bin]\n";
        return 1;
    }
    const char* path = argv[1];
    int n_threads_par = (argc > 2 && std::string(argv[2]) != "--dump") ? std::stoi(argv[2]) : 32;
    const char* dump_path = nullptr;
    for (int i = 2; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--dump") dump_path = argv[i + 1];
    }

    MDBundle m;
    if (!load_bundle(path, m)) {
        std::cerr << "Failed to load " << path << "\n";
        return 1;
    }

    Workspace* ws0 = new Workspace();
    if (dump_path) {
        dump_parity_trace(m, dump_path, *ws0);
    }

    // Legacy T=256 parity check vs embedded ref
    std::vector<float> R(m.A * 3), V(m.A * 3);
    rollout_law0(m, 256, R.data(), V.data(), *ws0);
    float e_l = 0;
    for (int i = 0; i < m.A * 3; ++i) e_l = std::max(e_l, std::fabs(R[i] - m.R_ref_l256[i]));
    rollout_mink(m, 256, R.data(), V.data(), *ws0);
    float e_m = 0;
    for (int i = 0; i < m.A * 3; ++i) e_m = std::max(e_m, std::fabs(R[i] - m.R_ref_m256[i]));

    const int N_TRIALS = 7;
    float sink = 0.0f;

    // 1. Law0 B=1, 1T (steady-state Verlet)
    std::vector<double> law0_b1_trials;
    {
        omp_set_num_threads(1);
        int T_l = 256, reps = 20;
        rollout_law0(m, 64, R.data(), V.data(), *ws0);
        for (int tr = 0; tr < N_TRIALS; ++tr) {
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) {
                rollout_law0(m, T_l, R.data(), V.data(), *ws0);
                sink += R[0];
            }
            auto t1 = std::chrono::steady_clock::now();
            law0_b1_trials.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / (double)(reps * T_l));
        }
    }

    // 2. Mink B=1, 1T (pure steady-state Verlet steps, init outside timer)
    std::vector<double> b1_1t_trials;
    {
        omp_set_num_threads(1);
        int T_b1 = (m.A <= 24) ? 256 : (m.A <= 45 ? 128 : 128);
        init_mink_state(m, R.data(), V.data(), *ws0);
        step_mink_verlet_N(m, 32, R.data(), V.data(), *ws0);
        for (int tr = 0; tr < N_TRIALS; ++tr) {
            init_mink_state(m, R.data(), V.data(), *ws0);
            auto t0 = std::chrono::steady_clock::now();
            step_mink_verlet_N(m, T_b1, R.data(), V.data(), *ws0);
            auto t1 = std::chrono::steady_clock::now();
            sink += R[0];
            b1_1t_trials.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / (double)T_b1);
        }
    }
    delete ws0;

    auto bench_batch_trials = [&](int B, int nth, int T_bat) -> std::vector<double> {
        std::vector<Workspace*> wss(B);
        for (int b = 0; b < B; ++b) wss[b] = new Workspace();
        std::vector<std::vector<float>> Rb(B, std::vector<float>(m.A * 3));
        std::vector<std::vector<float>> Vb(B, std::vector<float>(m.A * 3));
        omp_set_num_threads(nth);
        // Warmup
        #pragma omp parallel for schedule(static)
        for (int b = 0; b < B; ++b) {
            init_mink_state(m, Rb[b].data(), Vb[b].data(), *wss[b]);
            step_mink_verlet_N(m, 4, Rb[b].data(), Vb[b].data(), *wss[b]);
        }
        std::vector<double> trials;
        for (int tr = 0; tr < N_TRIALS; ++tr) {
            #pragma omp parallel for schedule(static)
            for (int b = 0; b < B; ++b) {
                init_mink_state(m, Rb[b].data(), Vb[b].data(), *wss[b]);
            }
            auto t0 = std::chrono::steady_clock::now();
            #pragma omp parallel for schedule(static)
            for (int b = 0; b < B; ++b) {
                step_mink_verlet_N(m, T_bat, Rb[b].data(), Vb[b].data(), *wss[b]);
            }
            auto t1 = std::chrono::steady_clock::now();
            sink += Rb[0][0];
            trials.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / (double)T_bat);
        }
        for (int b = 0; b < B; ++b) delete wss[b];
        return trials;
    };

    int T_b64_1t = (m.A <= 24) ? 64 : (m.A <= 45 ? 32 : 16);
    int T_b64_nt = 64;
    int T_b256_1t = (m.A <= 24) ? 16 : (m.A <= 45 ? 8 : 4);
    int T_b256_nt = 64;

    auto b64_1t  = bench_batch_trials(64,  1,             T_b64_1t);
    auto b64_nt  = bench_batch_trials(64,  n_threads_par, T_b64_nt);
    auto b256_1t = bench_batch_trials(256, 1,             T_b256_1t);
    auto b256_nt = bench_batch_trials(256, n_threads_par, T_b256_nt);

    std::cout << "{\n";
    std::cout << "  \"A\": " << m.A << ", \"dt_fs\": " << m.dt_fs
              << ", \"flops_per_step\": " << (long long)approx_flops_per_step(m.A)
              << ", \"law0_T256_max_diff\": " << std::scientific << std::setprecision(6) << e_l
              << ", \"mink16k_T256_max_diff\": " << e_m
              << ", \"checksum\": " << std::fixed << std::setprecision(4) << sink << ",\n";
    print_stats_json("law0_B1_1T",   1,   1,             law0_b1_trials, true);
    print_stats_json("mink_B1_1T",   1,   1,             b1_1t_trials,   true);
    print_stats_json("mink_B64_1T",  64,  1,             b64_1t,         true);
    print_stats_json("mink_B64_32T", 64,  n_threads_par, b64_nt,         true);
    print_stats_json("mink_B256_1T", 256, 1,             b256_1t,        true);
    print_stats_json("mink_B256_32T",256, n_threads_par, b256_nt,        false);
    std::cout << "}\n";
    return 0;
}
