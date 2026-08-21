/* tdpa.c -- Displacement damage tests
 * MT444 lookup, and the two damage models over the Fortran boundary. */

#include "../moa.h"
#include "tharns.h"

/* Iron-ish. ed = 40 eV, arc fits from Nordlund Table 1. */
#define TD_ED   40.0
#define TD_B   (-0.568)
#define TD_C    0.286

static void
mk_dnuc(mo_nucl_t *nuc, int with_dm)
{
    memset(nuc, 0, sizeof(*nuc));
    nuc->ZA    = 26056;
    nuc->awr   = 55.4;
    nuc->n_pts = 3;

    nuc->E[0] = 1.0;      nuc->E[1] = 100.0;   nuc->E[2] = 1.0e4;
    nuc->xs_t[0] = 10.0;  nuc->xs_t[1] = 10.0; nuc->xs_t[2] = 10.0;

    if (with_dm) {
        nuc->has_dm = 1;
        /* eV-barns, so tdam = xs_dm/xs_t is 100, 1000, 10000 eV. */
        nuc->xs_dm[0] = 1.0e3;
        nuc->xs_dm[1] = 1.0e4;
        nuc->xs_dm[2] = 1.0e5;
    }
}

/* ---- No MT444 reads zero, not garbage ---- */

static void t_dm_absent(void)
{
    mo_nucl_t nuc;

    mk_dnuc(&nuc, 0);
    CHFLT(xs_dmg(&nuc, 1.0),   0.0, 1.0e-12);
    CHFLT(xs_dmg(&nuc, 500.0), 0.0, 1.0e-12);
    PASS();
}
TH_REG("dpa", t_dm_absent)

/* ---- Lookup on and between grid points, and clamped outside ---- */

static void t_dm_look(void)
{
    mo_nucl_t nuc;

    mk_dnuc(&nuc, 1);
    CHFLT(xs_dmg(&nuc, 100.0),  1.0e4, 1.0);
    CHFLT(xs_dmg(&nuc, 50.5),   5.5e3, 1.0);   /* halfway, lin-lin */
    CHFLT(xs_dmg(&nuc, 1.0e-3), 1.0e3, 1.0);   /* below grid */
    CHFLT(xs_dmg(&nuc, 1.0e9),  1.0e5, 1.0);   /* above grid */
    PASS();
}
TH_REG("dpa", t_dm_look)

/* ---- NRT branches: below threshold, single displacement, linear ---- */

static void t_dm_nrt(void)
{
    CHFLT(dm_nrt1(20.0,    TD_ED), 0.0,  1.0e-12);
    CHFLT(dm_nrt1(50.0,    TD_ED), 1.0,  1.0e-12);
    CHFLT(dm_nrt1(1000.0,  TD_ED), 10.0, 1.0e-9);
    PASS();
}
TH_REG("dpa", t_dm_nrt)

/* ---- arc-dpa is unity at onset and cuts the count above it ---- */

static void t_dm_arc(void)
{
    double onset = 2.5 * TD_ED;

    CHFLT(dm_arc1(onset, TD_ED, TD_B, TD_C),
          dm_nrt1(onset, TD_ED), 1.0e-9);

    CHFLT(dm_arc1(1000.0,   TD_ED, TD_B, TD_C), 4.7906, 1.0e-3);
    CHFLT(dm_arc1(100000.0, TD_ED, TD_B, TD_C), 300.12, 1.0e-1);
    PASS();
}
TH_REG("dpa", t_dm_arc)

/* ---- Scoring: wt times displacements, and disabled when ed is unset ---- */

static void t_dm_score(void)
{
    mo_taly_t t;

    tl_init(&t);
    /* sig_dm/sig_t = 1000 eV per collision, so ten displacements. */
    tl_dmg(&t, 0, 0.5, 1.0e4, 10.0, TD_ED, 0.0, 0.0);
    CHFLT(t.bat[0], 5.0, 1.0e-9);

    /* ed <= 0 means the material never asked, so nothing scores. */
    tl_dmg(&t, 0, 0.5, 1.0e4, 10.0, 0.0, 0.0, 0.0);
    CHFLT(t.bat[0], 5.0, 1.0e-9);

    /* Negative b switches to arc, which must score less than NRT. */
    tl_init(&t);
    tl_dmg(&t, 0, 1.0, 1.0e4, 10.0, TD_ED, TD_B, TD_C);
    CHECK(t.bat[0] > 0.0 && t.bat[0] < 10.0);
    PASS();
}
TH_REG("dpa", t_dm_score)
