/* gp_cpu.c -- run the GPU kernel on the CPU, no GPU in the building.
 *
 * Same kernel, same physics, different muscle. Where gp_host.c hauls the
 * data over to an AMD card via HSA and gp_nv.c does the NVIDIA two-step,
 * this one points BarraCUDA's --cpu backend at gpu/tp_kern.cu, gets back a
 * plain x86-64 object with gp_kern in it, and just calls the thing. No
 * upload, no download, no kernarg origami: the kernel reads host pointers
 * straight off the stack like the honest C function it secretly compiled
 * down to.
 *
 * The SIMT bit is BarraCUDA's doing. The --cpu backend wraps the kernel
 * body in a thread loop and runs the threads one after another, so a
 * single call with the thread count tacked on the end covers a whole
 * launch. block_id is 0, grid_dim is 1, block_dim is the thread count, so
 * threadIdx.x sweeps 0 up to n_src and tid lands on a different particle
 * each lap. One call, every particle, no warps required.
 *
 * Why this exists: it is the only way to run Moa's actual GPU kernel, the
 * one BarraCUDA compiles, on a machine with no GPU, which is to say on a
 * CI runner. So it stands as the k_eff guard that proves a change to the
 * compiler did not quietly bend the physics out of shape. If Godiva still
 * comes back critical after the kernel has been through the full BarraCUDA
 * pipeline, the codegen is honest.
 *
 * One thing this host does that the HSA one never got round to: it feeds
 * the angular (mu-bar) and discrete-level tables the kernel asks for. The
 * kernel grew MF4 angular scatter and MF3 inelastic levels, and gp_host.c
 * was never updated to match, so it ships a nuclide header that is the
 * wrong shape and three pointers short. Here the header is built to the
 * kernel's real layout and the tables are flattened in alongside the cross
 * sections, so the inelastic and anisotropic paths run the way they read.
 */

#include "gp_host.h"
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>

/* ---- Kernel struct mirrors (must match tp_kern.cu byte for byte) ----
 * The nuclide header carries the mu/lev fields the kernel reads; leave
 * them out and every offset past n_res slides and the lookups read litter. */

typedef struct { float x,y,z,u,v,w,E,wt; int cell, alive; }     h_part_t;
typedef struct { unsigned s0,s1,s2,s3,s4,d; }                   h_rng_t;
typedef struct { int type; float A,B,C,D,E,F,G,H,J,K; }         h_surf_t;
typedef struct { int n_half, mat; float rho; int sh_off; }      h_cell_t;
typedef struct { int n_nuc, mn_off, pad; }                      h_mat_t;
typedef struct { int ZA; float awr; int n_pts, lrf;
                 float SPI, AP, EL, EH;
                 int n_res, xs_off, res_off,
                     n_mu, mu_off, n_lev, lev_off, pad; }        h_nhdr_t;
typedef struct { float Er, AJ, Gn, Gg, Gfa, Gfb; }             h_res_t;
typedef struct { float x, y, z, E; }                           h_site_t;

/* The kernel as BarraCUDA's --cpu backend exports it: every real param in
 * order, then the hidden thread count the SIMT loop runs to. The pointer
 * types here only have to be pointer-shaped for the SysV call to line up;
 * the kernel object carries its own idea of what they point at. */
extern void gp_kern(
    h_part_t *parts, h_rng_t *rngs, h_site_t *fbank, int *n_fbank,
    h_surf_t *surfs, h_cell_t *cells, int *csur, int *csen,
    h_mat_t *mats, int *mnid, float *mfrc,
    h_nhdr_t *nhdr, float *nE, float *nst, float *nsa, float *nsf,
    float *nse, float *nnu, h_res_t *nres,
    int n_part, int n_surf, int n_cell, int n_mat, int n_nuc,
    float k_eff, int fb_max,
    float *muE, float *muV, float *levQ, int *dbg,
    int nthreads);

/* ---- SplitMix32, for seeding xorwow ----
 * Same seeder the HSA host uses, so a given particle index gets the same
 * RNG stream on either road and the two backends stay comparable. */
static unsigned sm32(unsigned *st)
{
    unsigned z = (*st += 0x9E3779B9u);
    z = (z ^ (z >> 16)) * 0x85EBCA6Bu;
    z = (z ^ (z >> 13)) * 0xC2B2AE35u;
    return z ^ (z >> 16);
}

/* ---- gp_init ----
 * Flatten the geometry and the nuclear data into host buffers once, the
 * same shapes the kernel expects, and hang on to the pointers. No device,
 * so no kernel to load either: gp_kern is already linked in. */

int gp_init(gp_ctx_t *ctx, const mo_prob_t *prob, const char *hsaco_path)
{
    int i, j;
    (void)hsaco_path;   /* no .hsaco to load; the kernel is a linked symbol */

    memset(ctx, 0, sizeof(*ctx));
    ctx->loaded = 1;
    ctx->n_surf = prob->n_surf;
    ctx->n_cell = prob->n_cell;
    ctx->n_mat  = prob->n_mat;
    ctx->n_nuc  = prob->n_nucl;

    /* ---- Surfaces (double to float) ---- */
    {
        h_surf_t *hs = (h_surf_t *)calloc((size_t)prob->n_surf, sizeof(h_surf_t));
        if (!hs) goto fail;
        for (i = 0; i < prob->n_surf; i++) {
            const mo_surf_t *s = &prob->surf[i];
            hs[i].type = s->type;
            hs[i].A=(float)s->A; hs[i].B=(float)s->B; hs[i].C=(float)s->C;
            hs[i].D=(float)s->D; hs[i].E=(float)s->E; hs[i].F=(float)s->F;
            hs[i].G=(float)s->G; hs[i].H=(float)s->H; hs[i].J=(float)s->J;
            hs[i].K=(float)s->K;
        }
        ctx->d_surfs = hs;
    }

    /* ---- Cells, plus the flattened halfspace surf/sense lists ---- */
    {
        int tot = 0;
        for (i = 0; i < prob->n_cell; i++) tot += prob->cell[i].n_half;
        ctx->n_csur = tot;

        h_cell_t *hc = (h_cell_t *)calloc((size_t)prob->n_cell, sizeof(h_cell_t));
        int *sur = (int *)calloc((size_t)(tot + 1), sizeof(int));
        int *sen = (int *)calloc((size_t)(tot + 1), sizeof(int));
        if (!hc || !sur || !sen) { free(hc); free(sur); free(sen); goto fail; }

        int off = 0;
        for (i = 0; i < prob->n_cell; i++) {
            const mo_cell_t *c = &prob->cell[i];
            hc[i].n_half = c->n_half;
            hc[i].mat    = c->mat;
            hc[i].rho    = (float)c->rho;
            hc[i].sh_off = off;
            for (j = 0; j < c->n_half && j < MO_MAX_HALF; j++) {
                sur[off + j] = c->surf[j];
                sen[off + j] = c->sense[j];
            }
            off += c->n_half;
        }
        ctx->d_cells = hc; ctx->d_csur = sur; ctx->d_csen = sen;
    }

    /* ---- Materials, plus the flattened nuclide id/fraction lists ---- */
    {
        int tot = 0;
        for (i = 0; i < prob->n_mat; i++) tot += prob->mat[i].n_nuc;
        ctx->n_mnid = tot;

        h_mat_t *hm = (h_mat_t *)calloc((size_t)prob->n_mat, sizeof(h_mat_t));
        int   *mid  = (int   *)calloc((size_t)(tot + 1), sizeof(int));
        float *mfc  = (float *)calloc((size_t)(tot + 1), sizeof(float));
        if (!hm || !mid || !mfc) { free(hm); free(mid); free(mfc); goto fail; }

        int off = 0;
        for (i = 0; i < prob->n_mat; i++) {
            const mo_mat_t *m = &prob->mat[i];
            hm[i].n_nuc  = m->n_nuc;
            hm[i].mn_off = off;
            hm[i].pad    = 0;
            for (j = 0; j < m->n_nuc && j < MO_MAX_MNUC; j++) {
                mid[off + j] = m->nuc_id[j];
                mfc[off + j] = (float)m->frac[j];
            }
            off += m->n_nuc;
        }
        ctx->d_mats = hm; ctx->d_mnid = mid; ctx->d_mfrc = mfc;
    }

    /* ---- Nuclide data: headers, cross sections, resonances, and the
     * mu-bar and inelastic-level tables the kernel reads but the HSA host
     * forgot to pack ---- */
    {
        int tot_xs = 0, tot_res = 0, tot_mu = 0, tot_lev = 0;
        for (i = 0; i < prob->n_nucl; i++) {
            tot_xs  += prob->nucl[i].n_pts;
            tot_res += prob->nucl[i].n_res;
            tot_mu  += prob->nucl[i].n_mu;
            tot_lev += prob->nucl[i].n_lev;
        }
        ctx->n_xs  = tot_xs;
        ctx->n_res = tot_res;

        h_nhdr_t *hnh = (h_nhdr_t *)calloc((size_t)prob->n_nucl, sizeof(h_nhdr_t));
        float *fE  = (float *)calloc((size_t)(tot_xs  + 1), sizeof(float));
        float *fst = (float *)calloc((size_t)(tot_xs  + 1), sizeof(float));
        float *fsa = (float *)calloc((size_t)(tot_xs  + 1), sizeof(float));
        float *fsf = (float *)calloc((size_t)(tot_xs  + 1), sizeof(float));
        float *fse = (float *)calloc((size_t)(tot_xs  + 1), sizeof(float));
        float *fnu = (float *)calloc((size_t)(tot_xs  + 1), sizeof(float));
        h_res_t *fres = (h_res_t *)calloc((size_t)(tot_res + 1), sizeof(h_res_t));
        float *fmuE = (float *)calloc((size_t)(tot_mu  + 1), sizeof(float));
        float *fmuV = (float *)calloc((size_t)(tot_mu  + 1), sizeof(float));
        float *flev = (float *)calloc((size_t)(tot_lev + 1), sizeof(float));
        if (!hnh || !fE || !fst || !fsa || !fsf || !fse || !fnu || !fres
            || !fmuE || !fmuV || !flev) {
            free(hnh); free(fE); free(fst); free(fsa); free(fsf); free(fse);
            free(fnu); free(fres); free(fmuE); free(fmuV); free(flev);
            goto fail;
        }

        int xoff = 0, roff = 0, moff = 0, loff = 0;
        for (i = 0; i < prob->n_nucl; i++) {
            const mo_nucl_t *n = &prob->nucl[i];
            hnh[i].ZA      = n->ZA;
            hnh[i].awr     = (float)n->awr;
            hnh[i].n_pts   = n->n_pts;
            hnh[i].lrf     = n->lrf;
            hnh[i].SPI     = (float)n->SPI;
            hnh[i].AP      = (float)n->AP;
            hnh[i].EL      = (float)n->EL;
            hnh[i].EH      = (float)n->EH;
            hnh[i].n_res   = n->n_res;
            hnh[i].xs_off  = xoff;
            hnh[i].res_off = roff;
            hnh[i].n_mu    = n->n_mu;
            hnh[i].mu_off  = moff;
            hnh[i].n_lev   = n->n_lev;
            hnh[i].lev_off = loff;
            hnh[i].pad     = 0;

            for (j = 0; j < n->n_pts; j++) {
                fE[xoff + j]  = (float)n->E[j];
                fst[xoff + j] = (float)n->xs_t[j];
                fsa[xoff + j] = (float)n->xs_a[j];
                fsf[xoff + j] = (float)n->xs_f[j];
                fse[xoff + j] = (float)n->xs_el[j];
                fnu[xoff + j] = (float)n->nu[j];
            }
            xoff += n->n_pts;

            for (j = 0; j < n->n_res; j++) {
                fres[roff + j].Er  = (float)n->res[j].Er;
                fres[roff + j].AJ  = (float)n->res[j].AJ;
                fres[roff + j].Gn  = (float)n->res[j].Gn;
                fres[roff + j].Gg  = (float)n->res[j].Gg;
                fres[roff + j].Gfa = (float)n->res[j].Gfa;
                fres[roff + j].Gfb = (float)n->res[j].Gfb;
            }
            roff += n->n_res;

            for (j = 0; j < n->n_mu; j++) {
                fmuE[moff + j] = (float)n->mu_E[j];
                fmuV[moff + j] = (float)n->mu_bar[j];
            }
            moff += n->n_mu;

            for (j = 0; j < n->n_lev; j++)
                flev[loff + j] = (float)n->lev_Q[j];
            loff += n->n_lev;
        }

        ctx->d_nhdr = hnh;
        ctx->d_nE = fE; ctx->d_nst = fst; ctx->d_nsa = fsa;
        ctx->d_nsf = fsf; ctx->d_nse = fse; ctx->d_nnu = fnu;
        ctx->d_nres = fres;
        ctx->d_muE = fmuE; ctx->d_muV = fmuV; ctx->d_levQ = flev;
    }

    printf("moa: CPU-backend kernel ready -- %d surfs, %d cells, %d nucs, "
           "%d xs pts, %d resonances\n",
           ctx->n_surf, ctx->n_cell, ctx->n_nuc, ctx->n_xs, ctx->n_res);
    return 0;

fail:
    fprintf(stderr, "gp_init: host buffer alloc failed\n");
    gp_free(ctx);
    return -1;
}

/* ---- gp_batch ----
 * Build this batch's particles and RNG state, call the kernel once with
 * the particle count as the thread count, then read the fission bank back.
 * Everything is host memory, so the call hands the kernel real pointers and
 * the answers are sitting in the same buffers the moment it returns. */

int gp_batch(gp_ctx_t *ctx, mo_prob_t *prob,
             const mo_site_t *src_bank, int n_src,
             mo_site_t *fis_bank, int *n_fis)
{
    int i;

    if (!ctx->loaded || n_src <= 0) return -1;

    int fb_max = n_src * 3;                      /* roomy fission bank */
    if (fb_max > MO_MAX_PART) fb_max = MO_MAX_PART;

    h_part_t *hp  = (h_part_t *)calloc((size_t)n_src, sizeof(h_part_t));
    h_rng_t  *hr  = (h_rng_t  *)calloc((size_t)n_src, sizeof(h_rng_t));
    h_site_t *hfb = (h_site_t *)calloc((size_t)fb_max, sizeof(h_site_t));
    int      *dbg = (int      *)calloc((size_t)n_src, sizeof(int));
    int       nfb = 0;
    if (!hp || !hr || !hfb || !dbg) {
        free(hp); free(hr); free(hfb); free(dbg);
        return -1;
    }

    for (i = 0; i < n_src; i++) {
        hp[i].x  = (float)src_bank[i].x;
        hp[i].y  = (float)src_bank[i].y;
        hp[i].z  = (float)src_bank[i].z;
        hp[i].E  = (float)src_bank[i].E;
        hp[i].wt = (float)src_bank[i].wt;
        hp[i].alive = 1;

        /* cell lookup stays in double-precision CPU geometry */
        hp[i].cell = cg_find(prob, src_bank[i].x, src_bank[i].y, src_bank[i].z);
        if (hp[i].cell < 0 || prob->cell[hp[i].cell].mat < 0) {
            hp[i].alive = 0;
            hp[i].cell  = 0;
        }

        /* isotropic launch direction, sampled on the CPU */
        {
            double mu  = 2.0 * rn_dbl(&prob->rng) - 1.0;
            double phi = 2.0 * MO_PI * rn_dbl(&prob->rng);
            double st  = sqrt(1.0 - mu * mu);
            hp[i].u = (float)(st * cos(phi));
            hp[i].v = (float)(st * sin(phi));
            hp[i].w = (float)mu;
        }

        /* seed xorwow from the particle index, same as the HSA host */
        {
            unsigned seed = 42u ^ (unsigned)i;
            hr[i].s0 = sm32(&seed);
            hr[i].s1 = sm32(&seed);
            hr[i].s2 = sm32(&seed);
            hr[i].s3 = sm32(&seed);
            hr[i].s4 = sm32(&seed);
            hr[i].d  = 0;
        }
    }

    /* One call, n_src threads. block_id 0, block_dim n_src, so tid is the
     * particle index and the kernel's if(tid < n_part) lets the lot run. */
    gp_kern(hp, hr, hfb, &nfb,
            (h_surf_t *)ctx->d_surfs, (h_cell_t *)ctx->d_cells,
            (int *)ctx->d_csur, (int *)ctx->d_csen,
            (h_mat_t *)ctx->d_mats, (int *)ctx->d_mnid, (float *)ctx->d_mfrc,
            (h_nhdr_t *)ctx->d_nhdr, (float *)ctx->d_nE, (float *)ctx->d_nst,
            (float *)ctx->d_nsa, (float *)ctx->d_nsf, (float *)ctx->d_nse,
            (float *)ctx->d_nnu, (h_res_t *)ctx->d_nres,
            n_src, ctx->n_surf, ctx->n_cell, ctx->n_mat, ctx->n_nuc,
            (float)prob->k_eff, fb_max,
            (float *)ctx->d_muE, (float *)ctx->d_muV, (float *)ctx->d_levQ,
            dbg,
            n_src);

    if (nfb > fb_max) nfb = fb_max;
    if (nfb > MO_MAX_PART) nfb = MO_MAX_PART;

    for (i = 0; i < nfb; i++) {
        fis_bank[i].x  = (double)hfb[i].x;
        fis_bank[i].y  = (double)hfb[i].y;
        fis_bank[i].z  = (double)hfb[i].z;
        fis_bank[i].E  = (double)hfb[i].E;
        fis_bank[i].wt = 1.0;
    }
    *n_fis = nfb;

    free(hp); free(hr); free(hfb); free(dbg);
    return 0;
}

/* ---- gp_free ----
 * Hand back every buffer gp_init took out. No device to shut down, so this
 * is just a tidy run of frees and a wiped context. */

void gp_free(gp_ctx_t *ctx)
{
    free(ctx->d_surfs); free(ctx->d_cells); free(ctx->d_csur); free(ctx->d_csen);
    free(ctx->d_mats);  free(ctx->d_mnid);  free(ctx->d_mfrc);
    free(ctx->d_nhdr);  free(ctx->d_nE);    free(ctx->d_nst);  free(ctx->d_nsa);
    free(ctx->d_nsf);   free(ctx->d_nse);   free(ctx->d_nnu);  free(ctx->d_nres);
    free(ctx->d_muE);   free(ctx->d_muV);   free(ctx->d_levQ);
    memset(ctx, 0, sizeof(*ctx));
    printf("moa: CPU-backend kernel released\n");
}
