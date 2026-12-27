import numpy as np


class ZeroTensor:
    """A cumulant set to zero by the approximation, with no allocated array."""

    __slots__ = ()


def einsum(subscripts, *operands):
    """Return the additive contribution of a DSRG contraction."""
    if any(operand is None for operand in operands):
        raise TypeError("Unexpected None operand in a DSRG contraction.")
    if any(isinstance(operand, ZeroTensor) for operand in operands):
        return 0.0
    return np.einsum(subscripts, *operands, optimize=True)


class _DSRGHelper:
    """Spin-adapted DSRG contraction kernels.

    One-body operators are stored as their hole-particle blocks and two-body
    operators as the nine hole-hole-particle-particle blocks that are unique
    under the pair exchange X[ijab] = X[jiba]. Every operator these kernels
    take or produce is Hermitian, so the particle-hole blocks and the other
    member of each exchange pair are read as transposes of the stored ones.

    A commutator kernel accumulates [H, T] + [H, T]^dagger, the off-diagonal
    part of [H, T - T^dagger], into the stored blocks of its result. With
    store_large=False, H_T_C0 and H_T_C1_aa skip the terms of the ccav, ccvv
    and cavv blocks.
    """

    # elements of B['vv'] contracted at a time by the streamed kernels
    _chunk = 2**23

    def __init__(self, dsrg_obj):
        self.ncore = dsrg_obj.ncore
        self.nact = dsrg_obj.nact
        self.nvirt = dsrg_obj.nvirt

        self.hp_1_labels = ["ca", "cv", "av"]
        self.hp_2_labels = [
            "ccaa",
            "ccav",
            "ccvv",
            "caaa",
            "caav",
            "cava",
            "cavv",
            "aaav",
            "aavv",
        ]
        # DSRG-MRPT2 leaves out ccav, ccvv and cavv, the blocks with at most
        # one active index, and streams their terms (store_large=False).
        self.hp_2_small_labels = ["ccaa", "caaa", "caav", "cava", "aaav", "aavv"]
        self.non_od_1_labels = ["cc", "aa", "vv"]
        # The non-off-diagonal two-body blocks the kernels below read, one of
        # each Hermitian/exchange pair. Blocks with three or four virtual
        # indices are streamed from the three-index integrals by the
        # *_non_od_large kernels and never built.
        self.non_od_2_labels = [
            "cccc",
            "ccca",
            "cccv",
            "caca",
            "cacv",
            "caac",
            "cavc",
            "cvcv",
            "cvaa",
            "cvav",
            "cvvc",
            "cvva",
            "aaaa",
            "avav",
            "avva",
        ]
        self.dims = {"c": self.ncore, "a": self.nact, "v": self.nvirt}

    def make_tensor(self, labels):
        return {label: np.zeros(tuple(self.dims[l] for l in label)) for label in labels}

    # fmt: off
    @staticmethod
    def H_T_C0(F, V, T1, T2, S2, cumulants, scale=1.0, store_large=True):
        # 32 lines

        g1 = cumulants['gamma1']
        e1 = cumulants['eta1']
        l2 = cumulants['lambda2']
        l3 = cumulants['lambda3']

        C0 = 0.0
        C0 += scale * +2.000 * einsum('ma,ma->', F['ca'], T1['ca'])
        C0 += scale * +2.000 * einsum('ma,ma->', F['cv'], T1['cv'])
        C0 += scale * +1.000 * einsum('ve,ue,uv->', F['av'], T1['av'], g1)
        C0 += scale * -1.000 * einsum('mu,mv,uv->', F['ca'], T1['ca'], g1)
        C0 += scale * +1.000 * einsum('xe,vuye,uvxy->', F['av'], T2['aaav'], l2)
        C0 += scale * -1.000 * einsum('mv,muyx,uvxy->', F['ca'], T2['caaa'], l2)
        C0 += scale * +1.000 * einsum('yxve,ue,uvxy->', V['aaav'], T1['av'], l2)
        C0 += scale * -1.000 * einsum('myuv,mx,uvxy->', V['caaa'], T1['ca'], l2)
        C0 += scale * +0.250 * einsum('xuef,yvef,uv,xy->', V['aavv'], S2['aavv'], g1, g1)
        C0 += scale * +0.250 * einsum('mnvy,mnux,uv,xy->', V['ccaa'], S2['ccaa'], e1, e1)
        C0 += scale * +0.500 * einsum('mxve,myue,uv,xy->', V['caav'], S2['caav'], e1, g1)
        C0 += scale * +0.500 * einsum('mxev,myeu,uv,xy->', V['cava'], S2['cava'], e1, g1)
        C0 += scale * +0.250 * einsum('xwve,yzue,wz,uv,xy->', V['aaav'], S2['aaav'], g1, e1, g1)
        C0 += scale * +0.250 * einsum('mxvz,myuw,wz,uv,xy->', V['caaa'], S2['caaa'], e1, e1, g1)
        C0 += scale * +0.500 * einsum('mnuv,mnxy,uvxy->', V['ccaa'], T2['ccaa'], l2)
        C0 += scale * +0.500 * einsum('mwuv,mzxy,wz,uvxy->', V['caaa'], T2['caaa'], g1, l2)
        C0 += scale * +0.500 * einsum('xyef,uvef,uvxy->', V['aavv'], T2['aavv'], l2)
        C0 += scale * +0.500 * einsum('yxze,vuwe,wz,uvxy->', V['aaav'], T2['aaav'], e1, l2)
        C0 += scale * +1.000 * einsum('mxeu,mvey,uvxy->', V['cava'], S2['cava'], l2)
        C0 += scale * -1.000 * einsum('mxue,mvey,uvxy->', V['caav'], T2['cava'], l2)
        C0 += scale * -1.000 * einsum('mxve,muye,uvxy->', V['caav'], T2['caav'], l2)
        C0 += scale * +0.500 * einsum('xwue,vzye,wz,uvxy->', V['aaav'], S2['aaav'], g1, l2)
        C0 += scale * -0.500 * einsum('wxue,vzye,wz,uvxy->', V['aaav'], T2['aaav'], g1, l2)
        C0 += scale * -0.500 * einsum('wxve,zuye,wz,uvxy->', V['aaav'], T2['aaav'], g1, l2)
        C0 += scale * +0.500 * einsum('mxwu,mvzy,wz,uvxy->', V['caaa'], S2['caaa'], e1, l2)
        C0 += scale * -0.500 * einsum('mxuw,mvzy,wz,uvxy->', V['caaa'], T2['caaa'], e1, l2)
        C0 += scale * -0.500 * einsum('mxvw,muyz,wz,uvxy->', V['caaa'], T2['caaa'], e1, l2)
        if store_large:
            C0 += scale * +1.000 * einsum('mnef,mnef->', V['ccvv'], S2['ccvv'])
            C0 += scale * +1.000 * einsum('muef,mvef,uv->', V['cavv'], S2['cavv'], g1)
            C0 += scale * +1.000 * einsum('mnve,mnue,uv->', V['ccav'], S2['ccav'], e1)
        C0 += scale * +1.000 * einsum('yxwe,vuze,xyzuwv->', V['aaav'], T2['aaav'], l3)
        C0 += scale * -1.000 * einsum('mzuv,mwxy,xyzuwv->', V['caaa'], T2['caaa'], l3)

        return C0

    @staticmethod
    def H_T_C1_aa(C1, F, V, T1, T2, S2, cumulants, scale=1.0, store_large=True):
        # 60 lines

        g1 = cumulants['gamma1']
        e1 = cumulants['eta1']
        l2 = cumulants['lambda2']

        C1 += scale * -1.000 * einsum('iu,iv->uv', F['ca'], T1['ca'])
        C1 += scale * +2.000 * einsum('iu,ivuw->vw', F['ca'], T2['caaa'])
        C1 += scale * -1.000 * einsum('iu,ivwu->vw', F['ca'], T2['caaa'])
        C1 += scale * -1.000 * einsum('iu,ivwx,wu->vx', F['ca'], T2['caaa'], g1)
        C1 += scale * +0.500 * einsum('iu,ivwx,xu->vw', F['ca'], T2['caaa'], g1)
        C1 += scale * -1.000 * einsum('ia,iuva->uv', F['cv'], T2['caav'])
        C1 += scale * +2.000 * einsum('ia,iuav->uv', F['cv'], T2['cava'])
        C1 += scale * +1.000 * einsum('ua,va->vu', F['av'], T1['av'])
        C1 += scale * +1.000 * einsum('ua,vwxa,uw->vx', F['av'], T2['aaav'], g1)
        C1 += scale * -0.500 * einsum('ua,vwxa,uv->wx', F['av'], T2['aaav'], g1)
        C1 += scale * -0.500 * einsum('ijuv,ijwx,xv->uw', V['ccaa'], S2['ccaa'], e1)
        C1 += scale * +1.000 * einsum('iuvw,ixvw->xu', V['caaa'], S2['caaa'])
        C1 += scale * -0.500 * einsum('iuvw,iuxy,xv->wy', V['caaa'], S2['caaa'], e1)
        C1 += scale * -0.500 * einsum('iuvw,iuxy,yw->vx', V['caaa'], S2['caaa'], e1)
        C1 += scale * +0.250 * einsum('iuvw,ixyz,ux,yv->wz', V['caaa'], S2['caaa'], e1, e1)
        C1 += scale * +0.250 * einsum('iuvw,ixyz,zw,ux->vy', V['caaa'], S2['caaa'], e1, e1)
        C1 += scale * -0.500 * einsum('iuvw,ixvy,yw->xu', V['caaa'], S2['caaa'], g1)
        C1 += scale * -0.500 * einsum('iuvw,ixyw,yv->xu', V['caaa'], S2['caaa'], g1)
        C1 += scale * +0.250 * einsum('iuvw,ixyz,yv,zw->xu', V['caaa'], S2['caaa'], g1, g1)
        C1 += scale * -0.500 * einsum('iuvw,ixyz,uzwx->vy', V['caaa'], S2['caaa'], l2)
        C1 += scale * -0.500 * einsum('iuvw,ixyz,yuvw->xz', V['caaa'], S2['caaa'], l2)
        C1 += scale * +2.000 * einsum('iuvw,iv->wu', V['caaa'], T1['ca'])
        C1 += scale * -1.000 * einsum('iuvw,iw->vu', V['caaa'], T1['ca'])
        C1 += scale * -1.000 * einsum('iuvw,ix,xv->wu', V['caaa'], T1['ca'], g1)
        C1 += scale * +0.500 * einsum('iuvw,ix,xw->vu', V['caaa'], T1['ca'], g1)
        C1 += scale * +0.500 * einsum('iuvw,ixyz,zywv->xu', V['caaa'], T2['caaa'], l2)
        C1 += scale * +0.500 * einsum('iuvw,ixyz,uzvx->wy', V['caaa'], T2['caaa'], l2)
        C1 += scale * +0.500 * einsum('iuvw,ixyz,uyxv->wz', V['caaa'], T2['caaa'], l2)
        C1 += scale * -1.000 * einsum('iuvw,ixyz,yzvx->wu', V['caaa'], T2['caaa'], l2)
        C1 += scale * +0.500 * einsum('iuvw,ixyz,yzwx->vu', V['caaa'], T2['caaa'], l2)
        C1 += scale * +1.000 * einsum('iuva,iwva->wu', V['caav'], S2['caav'])
        C1 += scale * -1.000 * einsum('iuva,iuwa->vw', V['caav'], S2['caav'])
        C1 += scale * +0.500 * einsum('iuva,iwxa,uw->vx', V['caav'], S2['caav'], e1)
        C1 += scale * -0.500 * einsum('iuva,iwxa,xv->wu', V['caav'], S2['caav'], g1)
        C1 += scale * -1.000 * einsum('iuva,ia->vu', V['caav'], T1['cv'])
        C1 += scale * +1.000 * einsum('iuav,iwav->wu', V['cava'], S2['cava'])
        C1 += scale * -1.000 * einsum('iuav,iuaw->vw', V['cava'], S2['cava'])
        C1 += scale * +0.500 * einsum('iuav,iwax,uw->vx', V['cava'], S2['cava'], e1)
        C1 += scale * -0.500 * einsum('iuav,iwax,xv->wu', V['cava'], S2['cava'], g1)
        C1 += scale * +2.000 * einsum('iuav,ia->vu', V['cava'], T1['cv'])
        C1 += scale * -1.000 * einsum('uvwa,uvxa->wx', V['aaav'], S2['aaav'])
        C1 += scale * +0.500 * einsum('uvwa,xvya,ux->wy', V['aaav'], S2['aaav'], e1)
        C1 += scale * +0.500 * einsum('uvwa,uxya,vx->wy', V['aaav'], S2['aaav'], e1)
        C1 += scale * -0.250 * einsum('uvwa,xyza,ux,vy->wz', V['aaav'], S2['aaav'], e1, e1)
        C1 += scale * +0.500 * einsum('uvwa,xywa,vy->xu', V['aaav'], S2['aaav'], g1)
        C1 += scale * +0.500 * einsum('uvwa,xywa,ux->yv', V['aaav'], S2['aaav'], g1)
        C1 += scale * -0.250 * einsum('uvwa,xyza,zw,vy->xu', V['aaav'], S2['aaav'], g1, g1)
        C1 += scale * -0.250 * einsum('uvwa,xyza,zw,ux->yv', V['aaav'], S2['aaav'], g1, g1)
        C1 += scale * +0.500 * einsum('uvwa,xyza,uzwx->yv', V['aaav'], S2['aaav'], l2)
        C1 += scale * +0.500 * einsum('uvwa,xyza,vuyw->xz', V['aaav'], S2['aaav'], l2)
        C1 += scale * +1.000 * einsum('uvwa,xa,vx->wu', V['aaav'], T1['av'], g1)
        C1 += scale * -0.500 * einsum('uvwa,xa,ux->wv', V['aaav'], T1['av'], g1)
        C1 += scale * -0.500 * einsum('uvwa,xyza,vzwx->yu', V['aaav'], T2['aaav'], l2)
        C1 += scale * -0.500 * einsum('uvwa,xyza,vzyw->xu', V['aaav'], T2['aaav'], l2)
        C1 += scale * -0.500 * einsum('uvwa,xyza,uvxy->wz', V['aaav'], T2['aaav'], l2)
        C1 += scale * +1.000 * einsum('uvwa,xyza,vzyx->wu', V['aaav'], T2['aaav'], l2)
        C1 += scale * -0.500 * einsum('uvwa,xyza,uzyx->wv', V['aaav'], T2['aaav'], l2)
        C1 += scale * +0.500 * einsum('uvab,wxab,vx->wu', V['aavv'], S2['aavv'], g1)
        if store_large:
            C1 += scale * -1.000 * einsum('ijua,ijva->uv', V['ccav'], S2['ccav'])
            C1 += scale * +1.000 * einsum('iuab,ivab->vu', V['cavv'], S2['cavv'])

    @staticmethod
    def H_T_C2_aaaa(C2, F, V, T1, T2, S2, cumulants, scale=1.0):
        # 42 lines

        g1 = cumulants['gamma1']
        e1 = cumulants['eta1']

        C2 += scale * -1.000 * einsum('iu,ivwx->uvwx', F['ca'], T2['caaa'])
        C2 += scale * -1.000 * einsum('iu,ivwx->vuxw', F['ca'], T2['caaa'])
        C2 += scale * +1.000 * einsum('ua,vwxa->wvux', F['av'], T2['aaav'])
        C2 += scale * +1.000 * einsum('ua,vwxa->vwxu', F['av'], T2['aaav'])
        C2 += scale * +1.000 * einsum('ijuv,ijwx->uvwx', V['ccaa'], T2['ccaa'])
        C2 += scale * +1.000 * einsum('iuvw,ixvy->wxuy', V['caaa'], S2['caaa'])
        C2 += scale * +1.000 * einsum('iuvw,ixvy->xwyu', V['caaa'], S2['caaa'])
        C2 += scale * -0.500 * einsum('iuvw,ixyz,yv->wxuz', V['caaa'], S2['caaa'], g1)
        C2 += scale * -0.500 * einsum('iuvw,ixyz,yv->xwzu', V['caaa'], S2['caaa'], g1)
        C2 += scale * -1.000 * einsum('iuvw,ix->vwxu', V['caaa'], T1['ca'])
        C2 += scale * -1.000 * einsum('iuvw,ix->wvux', V['caaa'], T1['ca'])
        C2 += scale * +1.000 * einsum('iuvw,iuxy->wvyx', V['caaa'], T2['caaa'])
        C2 += scale * +1.000 * einsum('iuvw,iuxy->vwxy', V['caaa'], T2['caaa'])
        C2 += scale * -1.000 * einsum('iuvw,ixwy->vxuy', V['caaa'], T2['caaa'])
        C2 += scale * -1.000 * einsum('iuvw,ixwy->xvyu', V['caaa'], T2['caaa'])
        C2 += scale * -1.000 * einsum('iuvw,ixyw->xvuy', V['caaa'], T2['caaa'])
        C2 += scale * -1.000 * einsum('iuvw,ixyw->vxyu', V['caaa'], T2['caaa'])
        C2 += scale * -0.500 * einsum('iuvw,ixyz,ux->wvzy', V['caaa'], T2['caaa'], e1)
        C2 += scale * -0.500 * einsum('iuvw,ixyz,ux->vwyz', V['caaa'], T2['caaa'], e1)
        C2 += scale * +0.500 * einsum('iuvw,ixyz,yw->vxuz', V['caaa'], T2['caaa'], g1)
        C2 += scale * +0.500 * einsum('iuvw,ixyz,yw->xvzu', V['caaa'], T2['caaa'], g1)
        C2 += scale * +0.500 * einsum('iuvw,ixyz,zw->xvuy', V['caaa'], T2['caaa'], g1)
        C2 += scale * +0.500 * einsum('iuvw,ixyz,zw->vxyu', V['caaa'], T2['caaa'], g1)
        C2 += scale * -1.000 * einsum('iuva,iwxa->wvux', V['caav'], T2['caav'])
        C2 += scale * -1.000 * einsum('iuva,iwxa->vwxu', V['caav'], T2['caav'])
        C2 += scale * -1.000 * einsum('iuva,iwax->vwux', V['caav'], T2['cava'])
        C2 += scale * -1.000 * einsum('iuva,iwax->wvxu', V['caav'], T2['cava'])
        C2 += scale * +1.000 * einsum('iuav,iwax->vwux', V['cava'], S2['cava'])
        C2 += scale * +1.000 * einsum('iuav,iwax->wvxu', V['cava'], S2['cava'])
        C2 += scale * +0.500 * einsum('uvwa,xyza,vy->wxuz', V['aaav'], S2['aaav'], g1)
        C2 += scale * +0.500 * einsum('uvwa,xyza,vy->xwzu', V['aaav'], S2['aaav'], g1)
        C2 += scale * +1.000 * einsum('uvwa,xa->xwvu', V['aaav'], T1['av'])
        C2 += scale * +1.000 * einsum('uvwa,xa->wxuv', V['aaav'], T1['av'])
        C2 += scale * +1.000 * einsum('uvwa,xywa->xyuv', V['aaav'], T2['aaav'])
        C2 += scale * +1.000 * einsum('uvwa,xywa->yxvu', V['aaav'], T2['aaav'])
        C2 += scale * -0.500 * einsum('uvwa,xyza,zw->xyuv', V['aaav'], T2['aaav'], g1)
        C2 += scale * -0.500 * einsum('uvwa,xyza,zw->yxvu', V['aaav'], T2['aaav'], g1)
        C2 += scale * -0.500 * einsum('uvwa,xyza,uy->wxvz', V['aaav'], T2['aaav'], g1)
        C2 += scale * -0.500 * einsum('uvwa,xyza,uy->xwzv', V['aaav'], T2['aaav'], g1)
        C2 += scale * -0.500 * einsum('uvwa,xyza,ux->ywvz', V['aaav'], T2['aaav'], g1)
        C2 += scale * -0.500 * einsum('uvwa,xyza,ux->wyzv', V['aaav'], T2['aaav'], g1)
        C2 += scale * +1.000 * einsum('uvab,wxab->wxuv', V['aavv'], T2['aavv'])

    @staticmethod
    def H1_T1_C1(C1, F, T1, cumulants, scale=1.0):
        # 6 lines

        C1["ca"] += scale * +1.000 * einsum('ia,ua->iu', F['cv'], T1['av'])
        C1["ca"] += scale * +1.000 * einsum('ua,ia->iu', F['av'], T1['cv'])
        C1["cv"] += scale * -1.000 * einsum('iu,ua->ia', F['ca'], T1['av'])
        C1["cv"] += scale * +1.000 * einsum('ua,iu->ia', F['av'], T1['ca'])
        C1["av"] += scale * -1.000 * einsum('iu,ia->ua', F['ca'], T1['cv'])
        C1["av"] += scale * -1.000 * einsum('ia,iu->ua', F['cv'], T1['ca'])

    @staticmethod
    def H1_T2_C1(C1, F, T2, cumulants, scale=1.0):
        # 24 lines

        g1 = cumulants['gamma1']

        C1["ca"] += scale * +2.000 * einsum('iu,jivu->jv', F['ca'], T2['ccaa'])
        C1["ca"] += scale * -1.000 * einsum('iu,ijvu->jv', F['ca'], T2['ccaa'])
        C1["ca"] += scale * -1.000 * einsum('iu,jivw,wu->jv', F['ca'], T2['ccaa'], g1)
        C1["ca"] += scale * +0.500 * einsum('iu,ijvw,wu->jv', F['ca'], T2['ccaa'], g1)
        C1["ca"] += scale * +2.000 * einsum('ia,jiua->ju', F['cv'], T2['ccav'])
        C1["ca"] += scale * -1.000 * einsum('ia,ijua->ju', F['cv'], T2['ccav'])
        C1["ca"] += scale * +1.000 * einsum('ua,ivwa,uv->iw', F['av'], T2['caav'], g1)
        C1["ca"] += scale * -0.500 * einsum('ua,ivaw,uv->iw', F['av'], T2['cava'], g1)
        C1["cv"] += scale * +2.000 * einsum('iu,ijua->ja', F['ca'], T2['ccav'])
        C1["cv"] += scale * -1.000 * einsum('iu,jiua->ja', F['ca'], T2['ccav'])
        C1["cv"] += scale * -1.000 * einsum('iu,ijva,vu->ja', F['ca'], T2['ccav'], g1)
        C1["cv"] += scale * +0.500 * einsum('iu,jiva,vu->ja', F['ca'], T2['ccav'], g1)
        C1["cv"] += scale * +2.000 * einsum('ia,jiba->jb', F['cv'], T2['ccvv'])
        C1["cv"] += scale * -1.000 * einsum('ia,ijba->jb', F['cv'], T2['ccvv'])
        C1["cv"] += scale * +1.000 * einsum('ua,ivba,uv->ib', F['av'], T2['cavv'], g1)
        C1["cv"] += scale * -0.500 * einsum('ua,ivab,uv->ib', F['av'], T2['cavv'], g1)
        C1["av"] += scale * +2.000 * einsum('iu,ivua->va', F['ca'], T2['caav'])
        C1["av"] += scale * -1.000 * einsum('iu,ivwa,wu->va', F['ca'], T2['caav'], g1)
        C1["av"] += scale * -1.000 * einsum('iu,ivau->va', F['ca'], T2['cava'])
        C1["av"] += scale * +0.500 * einsum('iu,ivaw,wu->va', F['ca'], T2['cava'], g1)
        C1["av"] += scale * +2.000 * einsum('ia,iuab->ub', F['cv'], T2['cavv'])
        C1["av"] += scale * -1.000 * einsum('ia,iuba->ub', F['cv'], T2['cavv'])
        C1["av"] += scale * +1.000 * einsum('ua,vwba,uw->vb', F['av'], T2['aavv'], g1)
        C1["av"] += scale * -0.500 * einsum('ua,vwba,uv->wb', F['av'], T2['aavv'], g1)

    @staticmethod
    def H2_T1_C1(C1, V, T1, cumulants, scale=1.0):
        # 24 lines

        g1 = cumulants['gamma1']

        C1["ca"] += scale * +2.000 * einsum('ijuv,jv->iu', V['ccaa'], T1['ca'])
        C1["ca"] += scale * -1.000 * einsum('ijuv,ju->iv', V['ccaa'], T1['ca'])
        C1["ca"] += scale * -1.000 * einsum('ijuv,jw,wv->iu', V['ccaa'], T1['ca'], g1)
        C1["ca"] += scale * +0.500 * einsum('ijuv,jw,wu->iv', V['ccaa'], T1['ca'], g1)
        C1["ca"] += scale * +2.000 * einsum('ijua,ja->iu', V['ccav'], T1['cv'])
        C1["ca"] += scale * -1.000 * einsum('ijua,ia->ju', V['ccav'], T1['cv'])
        C1["ca"] += scale * +1.000 * einsum('iuva,wa,uw->iv', V['caav'], T1['av'], g1)
        C1["ca"] += scale * -0.500 * einsum('iuav,wa,uw->iv', V['cava'], T1['av'], g1)
        C1["cv"] += scale * +2.000 * einsum('ijua,iu->ja', V['ccav'], T1['ca'])
        C1["cv"] += scale * -1.000 * einsum('ijua,ju->ia', V['ccav'], T1['ca'])
        C1["cv"] += scale * -1.000 * einsum('ijua,iv,vu->ja', V['ccav'], T1['ca'], g1)
        C1["cv"] += scale * +0.500 * einsum('ijua,jv,vu->ia', V['ccav'], T1['ca'], g1)
        C1["cv"] += scale * +2.000 * einsum('ijab,jb->ia', V['ccvv'], T1['cv'])
        C1["cv"] += scale * -1.000 * einsum('ijab,ja->ib', V['ccvv'], T1['cv'])
        C1["cv"] += scale * +1.000 * einsum('iuab,vb,uv->ia', V['cavv'], T1['av'], g1)
        C1["cv"] += scale * -0.500 * einsum('iuab,va,uv->ib', V['cavv'], T1['av'], g1)
        C1["av"] += scale * +2.000 * einsum('iuva,iv->ua', V['caav'], T1['ca'])
        C1["av"] += scale * -1.000 * einsum('iuva,iw,wv->ua', V['caav'], T1['ca'], g1)
        C1["av"] += scale * -1.000 * einsum('iuav,iv->ua', V['cava'], T1['ca'])
        C1["av"] += scale * +0.500 * einsum('iuav,iw,wv->ua', V['cava'], T1['ca'], g1)
        C1["av"] += scale * +2.000 * einsum('iuab,ia->ub', V['cavv'], T1['cv'])
        C1["av"] += scale * -1.000 * einsum('iuab,ib->ua', V['cavv'], T1['cv'])
        C1["av"] += scale * +1.000 * einsum('uvab,wb,vw->ua', V['aavv'], T1['av'], g1)
        C1["av"] += scale * -0.500 * einsum('uvab,wa,vw->ub', V['aavv'], T1['av'], g1)

    @staticmethod
    def H2_T2_C1(C1, V, T2, S2, cumulants, scale=1.0):
        # 106 lines

        g1 = cumulants['gamma1']
        e1 = cumulants['eta1']
        l2 = cumulants['lambda2']

        C1["ca"] += scale * +1.000 * einsum('ijuv,jwvu->iw', V['ccaa'], S2['caaa'])
        C1["ca"] += scale * -0.500 * einsum('ijuv,jwvx,xu->iw', V['ccaa'], S2['caaa'], g1)
        C1["ca"] += scale * -0.500 * einsum('ijuv,jwxu,xv->iw', V['ccaa'], S2['caaa'], g1)
        C1["ca"] += scale * +0.250 * einsum('ijuv,jwxy,xv,yu->iw', V['ccaa'], S2['caaa'], g1, g1)
        C1["ca"] += scale * +0.500 * einsum('ijuv,jwxy,yxuv->iw', V['ccaa'], T2['caaa'], l2)
        C1["ca"] += scale * -1.000 * einsum('ijuv,iwxy,xyuw->jv', V['ccaa'], T2['caaa'], l2)
        C1["ca"] += scale * +0.500 * einsum('ijuv,jwxy,xyuw->iv', V['ccaa'], T2['caaa'], l2)
        C1["ca"] += scale * +1.000 * einsum('ijua,ivua->jv', V['ccav'], S2['caav'])
        C1["ca"] += scale * -0.500 * einsum('ijua,ivwa,wu->jv', V['ccav'], S2['caav'], g1)
        C1["ca"] += scale * +1.000 * einsum('ijua,jvau->iv', V['ccav'], S2['cava'])
        C1["ca"] += scale * -0.500 * einsum('ijua,jvaw,wu->iv', V['ccav'], S2['cava'], g1)
        C1["ca"] += scale * +1.000 * einsum('ijab,juba->iu', V['ccvv'], S2['cavv'])
        C1["ca"] += scale * +1.000 * einsum('iuvw,jiwv->ju', V['caaa'], S2['ccaa'])
        C1["ca"] += scale * -0.500 * einsum('iuvw,jixv,xw->ju', V['caaa'], S2['ccaa'], g1)
        C1["ca"] += scale * -0.500 * einsum('iuvw,ijxw,xv->ju', V['caaa'], S2['ccaa'], g1)
        C1["ca"] += scale * +0.250 * einsum('iuvw,jixy,yv,xw->ju', V['caaa'], S2['ccaa'], g1, g1)
        C1["ca"] += scale * -0.500 * einsum('iuvw,ijxy,xuvw->jy', V['caaa'], S2['ccaa'], l2)
        C1["ca"] += scale * +0.500 * einsum('iuvw,jixy,xywv->ju', V['caaa'], T2['ccaa'], l2)
        C1["ca"] += scale * +1.000 * einsum('iuva,ijva->ju', V['caav'], S2['ccav'])
        C1["ca"] += scale * -0.500 * einsum('iuva,ijwa,wv->ju', V['caav'], S2['ccav'], g1)
        C1["ca"] += scale * +0.500 * einsum('iuva,wxva,ux->iw', V['caav'], S2['aaav'], g1)
        C1["ca"] += scale * -0.250 * einsum('iuva,wxya,yv,ux->iw', V['caav'], S2['aaav'], g1, g1)
        C1["ca"] += scale * -0.500 * einsum('iuva,wxya,uyvw->ix', V['caav'], T2['aaav'], l2)
        C1["ca"] += scale * -0.500 * einsum('iuva,wxya,uyxv->iw', V['caav'], T2['aaav'], l2)
        C1["ca"] += scale * +1.000 * einsum('iuva,wxya,uyxw->iv', V['caav'], T2['aaav'], l2)
        C1["ca"] += scale * +1.000 * einsum('iuav,jiva->ju', V['cava'], S2['ccav'])
        C1["ca"] += scale * -0.500 * einsum('iuav,jiwa,wv->ju', V['cava'], S2['ccav'], g1)
        C1["ca"] += scale * +0.500 * einsum('iuav,wxva,uw->ix', V['cava'], S2['aaav'], g1)
        C1["ca"] += scale * -0.250 * einsum('iuav,wxya,yv,uw->ix', V['cava'], S2['aaav'], g1, g1)
        C1["ca"] += scale * +0.500 * einsum('iuav,wxya,uyvw->ix', V['cava'], S2['aaav'], l2)
        C1["ca"] += scale * -0.500 * einsum('iuav,wxya,uyxw->iv', V['cava'], T2['aaav'], l2)
        C1["ca"] += scale * +1.000 * einsum('iuab,jiba->ju', V['cavv'], S2['ccvv'])
        C1["ca"] += scale * +0.500 * einsum('iuab,vwab,uw->iv', V['cavv'], S2['aavv'], g1)
        C1["ca"] += scale * +0.500 * einsum('uvwa,ixwa,vx->iu', V['aaav'], S2['caav'], g1)
        C1["ca"] += scale * -0.250 * einsum('uvwa,ixya,yw,vx->iu', V['aaav'], S2['caav'], g1, g1)
        C1["ca"] += scale * +0.500 * einsum('uvwa,ixya,vuxw->iy', V['aaav'], S2['caav'], l2)
        C1["ca"] += scale * +0.500 * einsum('uvwa,ixaw,ux->iv', V['aaav'], S2['cava'], g1)
        C1["ca"] += scale * -0.250 * einsum('uvwa,ixay,yw,ux->iv', V['aaav'], S2['cava'], g1, g1)
        C1["ca"] += scale * +0.500 * einsum('uvwa,ixay,uywx->iv', V['aaav'], S2['cava'], l2)
        C1["ca"] += scale * -0.500 * einsum('uvwa,ixya,vyxw->iu', V['aaav'], T2['caav'], l2)
        C1["ca"] += scale * -0.500 * einsum('uvwa,ixay,vywx->iu', V['aaav'], T2['cava'], l2)
        C1["ca"] += scale * +0.500 * einsum('uvab,iwab,vw->iu', V['aavv'], S2['cavv'], g1)
        C1["cv"] += scale * -1.000 * einsum('ijua,ivwx,wxuv->ja', V['ccav'], T2['caaa'], l2)
        C1["cv"] += scale * +0.500 * einsum('ijua,jvwx,wxuv->ia', V['ccav'], T2['caaa'], l2)
        C1["cv"] += scale * -0.500 * einsum('iuvw,ijxa,xuvw->ja', V['caaa'], S2['ccav'], l2)
        C1["cv"] += scale * -0.500 * einsum('iuvw,wvxa,xu->ia', V['caaa'], S2['aaav'], e1)
        C1["cv"] += scale * -0.250 * einsum('iuvw,xyua,vy,wx->ia', V['caaa'], S2['aaav'], e1, e1)
        C1["cv"] += scale * +0.250 * einsum('iuvw,wxya,vx,yu->ia', V['caaa'], S2['aaav'], e1, e1)
        C1["cv"] += scale * +0.250 * einsum('iuvw,xvya,yu,wx->ia', V['caaa'], S2['aaav'], e1, e1)
        C1["cv"] += scale * -0.500 * einsum('iuvw,xvya,wyux->ia', V['caaa'], S2['aaav'], l2)
        C1["cv"] += scale * -0.500 * einsum('iuvw,xyua,vwyx->ia', V['caaa'], T2['aaav'], l2)
        C1["cv"] += scale * +0.500 * einsum('iuvw,xwya,vyux->ia', V['caaa'], T2['aaav'], l2)
        C1["cv"] += scale * +0.500 * einsum('iuvw,wxya,vyxu->ia', V['caaa'], T2['aaav'], l2)
        C1["cv"] += scale * +1.000 * einsum('iuab,vwxb,uxwv->ia', V['cavv'], T2['aaav'], l2)
        C1["cv"] += scale * -0.500 * einsum('iuab,vwxa,uxwv->ib', V['cavv'], T2['aaav'], l2)
        C1["cv"] += scale * +0.500 * einsum('uvwa,ixvu,wx->ia', V['aaav'], S2['caaa'], g1)
        C1["cv"] += scale * +0.250 * einsum('uvwa,iwxy,yu,xv->ia', V['aaav'], S2['caaa'], g1, g1)
        C1["cv"] += scale * -0.250 * einsum('uvwa,ixyu,yv,wx->ia', V['aaav'], S2['caaa'], g1, g1)
        C1["cv"] += scale * -0.250 * einsum('uvwa,ixvy,yu,wx->ia', V['aaav'], S2['caaa'], g1, g1)
        C1["cv"] += scale * +0.500 * einsum('uvwa,ixvy,wyux->ia', V['aaav'], S2['caaa'], l2)
        C1["cv"] += scale * +0.500 * einsum('uvwa,ixba,vuxw->ib', V['aaav'], S2['cavv'], l2)
        C1["cv"] += scale * +0.500 * einsum('uvwa,iwxy,xyvu->ia', V['aaav'], T2['caaa'], l2)
        C1["cv"] += scale * -0.500 * einsum('uvwa,ixuy,wyvx->ia', V['aaav'], T2['caaa'], l2)
        C1["cv"] += scale * -0.500 * einsum('uvwa,ixyu,wyxv->ia', V['aaav'], T2['caaa'], l2)
        C1["av"] += scale * -0.500 * einsum('ijuv,jiwa,wv->ua', V['ccaa'], S2['ccav'], e1)
        C1["av"] += scale * -0.500 * einsum('ijua,jivw,wu->va', V['ccav'], S2['ccaa'], e1)
        C1["av"] += scale * -1.000 * einsum('ijua,ijba->ub', V['ccav'], S2['ccvv'])
        C1["av"] += scale * -1.000 * einsum('ijab,ijub->ua', V['ccvv'], S2['ccav'])
        C1["av"] += scale * -0.500 * einsum('iuvw,iuxa,xv->wa', V['caaa'], S2['caav'], e1)
        C1["av"] += scale * +0.250 * einsum('iuvw,ixya,ux,yv->wa', V['caaa'], S2['caav'], e1, e1)
        C1["av"] += scale * -0.500 * einsum('iuvw,ixya,yuvw->xa', V['caaa'], S2['caav'], l2)
        C1["av"] += scale * -0.500 * einsum('iuvw,iuax,xw->va', V['caaa'], S2['cava'], e1)
        C1["av"] += scale * +0.250 * einsum('iuvw,ixay,yw,ux->va', V['caaa'], S2['cava'], e1, e1)
        C1["av"] += scale * -0.500 * einsum('iuvw,ixay,uywx->va', V['caaa'], S2['cava'], l2)
        C1["av"] += scale * +0.500 * einsum('iuvw,ixya,uyxv->wa', V['caaa'], T2['caav'], l2)
        C1["av"] += scale * +0.500 * einsum('iuvw,ixay,uyvx->wa', V['caaa'], T2['cava'], l2)
        C1["av"] += scale * -0.500 * einsum('iuva,iuwx,wv->xa', V['caav'], S2['caaa'], e1)
        C1["av"] += scale * +0.250 * einsum('iuva,iwxy,uw,xv->ya', V['caav'], S2['caaa'], e1, e1)
        C1["av"] += scale * -1.000 * einsum('iuva,iuba->vb', V['caav'], S2['cavv'])
        C1["av"] += scale * +0.500 * einsum('iuva,iwba,uw->vb', V['caav'], S2['cavv'], e1)
        C1["av"] += scale * +0.500 * einsum('iuva,iwxy,uyvw->xa', V['caav'], T2['caaa'], l2)
        C1["av"] += scale * +0.500 * einsum('iuva,iwxy,uxwv->ya', V['caav'], T2['caaa'], l2)
        C1["av"] += scale * -1.000 * einsum('iuva,iwxy,xyvw->ua', V['caav'], T2['caaa'], l2)
        C1["av"] += scale * -0.500 * einsum('iuav,iuwx,xv->wa', V['cava'], S2['caaa'], e1)
        C1["av"] += scale * +0.250 * einsum('iuav,iwxy,yv,uw->xa', V['cava'], S2['caaa'], e1, e1)
        C1["av"] += scale * -0.500 * einsum('iuav,iwxy,uyvw->xa', V['cava'], S2['caaa'], l2)
        C1["av"] += scale * -1.000 * einsum('iuav,iuab->vb', V['cava'], S2['cavv'])
        C1["av"] += scale * +0.500 * einsum('iuav,iwab,uw->vb', V['cava'], S2['cavv'], e1)
        C1["av"] += scale * +0.500 * einsum('iuav,iwxy,xyvw->ua', V['cava'], T2['caaa'], l2)
        C1["av"] += scale * -1.000 * einsum('iuab,iuvb->va', V['cavv'], S2['caav'])
        C1["av"] += scale * +0.500 * einsum('iuab,ivwb,uv->wa', V['cavv'], S2['caav'], e1)
        C1["av"] += scale * -1.000 * einsum('iuab,iuav->vb', V['cavv'], S2['cava'])
        C1["av"] += scale * +0.500 * einsum('iuab,ivaw,uv->wb', V['cavv'], S2['cava'], e1)
        C1["av"] += scale * -1.000 * einsum('uvwa,uvba->wb', V['aaav'], S2['aavv'])
        C1["av"] += scale * +0.500 * einsum('uvwa,xvba,ux->wb', V['aaav'], S2['aavv'], e1)
        C1["av"] += scale * +0.500 * einsum('uvwa,uxba,vx->wb', V['aaav'], S2['aavv'], e1)
        C1["av"] += scale * -0.250 * einsum('uvwa,xyba,ux,vy->wb', V['aaav'], S2['aavv'], e1, e1)
        C1["av"] += scale * +0.500 * einsum('uvwa,xyab,vuxw->yb', V['aaav'], S2['aavv'], l2)
        C1["av"] += scale * -0.500 * einsum('uvwa,xyba,uvxy->wb', V['aaav'], T2['aavv'], l2)
        C1["av"] += scale * -1.000 * einsum('uvab,uvwb->wa', V['aavv'], S2['aaav'])
        C1["av"] += scale * +0.500 * einsum('uvab,wvxb,uw->xa', V['aavv'], S2['aaav'], e1)
        C1["av"] += scale * +0.500 * einsum('uvab,uwxb,vw->xa', V['aavv'], S2['aaav'], e1)
        C1["av"] += scale * -0.250 * einsum('uvab,wxyb,uw,vx->ya', V['aavv'], S2['aaav'], e1, e1)
        C1["av"] += scale * -0.500 * einsum('uvab,wxyb,uvwx->ya', V['aavv'], T2['aaav'], l2)
        C1["av"] += scale * +1.000 * einsum('uvab,wxya,uyxw->vb', V['aavv'], T2['aaav'], l2)
        C1["av"] += scale * -0.500 * einsum('uvab,wxya,vyxw->ub', V['aavv'], T2['aaav'], l2)

    @staticmethod
    def H1_T2_C2(C2, F, T2, cumulants, scale=1.0):
        # 36 lines

        C2["ccaa"] += scale * -1.000 * einsum('iu,juvw->ijwv', F['ca'], T2['caaa'])
        C2["ccaa"] += scale * -1.000 * einsum('iu,juvw->jivw', F['ca'], T2['caaa'])
        C2["ccaa"] += scale * +1.000 * einsum('ua,ijva->jiuv', F['av'], T2['ccav'])
        C2["ccaa"] += scale * +1.000 * einsum('ua,ijva->ijvu', F['av'], T2['ccav'])
        C2["ccav"] += scale * -1.000 * einsum('iu,juva->jiva', F['ca'], T2['caav'])
        C2["ccav"] += scale * -1.000 * einsum('iu,juav->ijva', F['ca'], T2['cava'])
        C2["ccav"] += scale * +1.000 * einsum('ua,ijuv->jiva', F['av'], T2['ccaa'])
        C2["ccav"] += scale * +1.000 * einsum('ua,ijab->ijub', F['av'], T2['ccvv'])
        C2["ccvv"] += scale * -1.000 * einsum('iu,juab->ijba', F['ca'], T2['cavv'])
        C2["ccvv"] += scale * -1.000 * einsum('iu,juab->jiab', F['ca'], T2['cavv'])
        C2["ccvv"] += scale * +1.000 * einsum('ua,ijub->ijab', F['av'], T2['ccav'])
        C2["ccvv"] += scale * +1.000 * einsum('ua,ijub->jiba', F['av'], T2['ccav'])
        C2["caaa"] += scale * -1.000 * einsum('iu,ijvw->juwv', F['ca'], T2['ccaa'])
        C2["caaa"] += scale * +1.000 * einsum('ia,uvwa->iwvu', F['cv'], T2['aaav'])
        C2["caaa"] += scale * +1.000 * einsum('ua,ivwa->ivwu', F['av'], T2['caav'])
        C2["caaa"] += scale * +1.000 * einsum('ua,ivaw->ivuw', F['av'], T2['cava'])
        C2["caav"] += scale * -1.000 * einsum('iu,jiva->juva', F['ca'], T2['ccav'])
        C2["caav"] += scale * -1.000 * einsum('iu,uvwa->ivwa', F['ca'], T2['aaav'])
        C2["caav"] += scale * +1.000 * einsum('ua,ivwu->ivwa', F['av'], T2['caaa'])
        C2["caav"] += scale * +1.000 * einsum('ua,ivab->ivub', F['av'], T2['cavv'])
        C2["cava"] += scale * -1.000 * einsum('iu,ijva->juav', F['ca'], T2['ccav'])
        C2["cava"] += scale * -1.000 * einsum('iu,vuwa->ivaw', F['ca'], T2['aaav'])
        C2["cava"] += scale * +1.000 * einsum('ua,ivuw->ivaw', F['av'], T2['caaa'])
        C2["cava"] += scale * +1.000 * einsum('ua,ivba->ivbu', F['av'], T2['cavv'])
        C2["cavv"] += scale * -1.000 * einsum('iu,ijab->juba', F['ca'], T2['ccvv'])
        C2["cavv"] += scale * -1.000 * einsum('iu,uvab->ivab', F['ca'], T2['aavv'])
        C2["cavv"] += scale * +1.000 * einsum('ua,ivub->ivab', F['av'], T2['caav'])
        C2["cavv"] += scale * +1.000 * einsum('ua,ivbu->ivba', F['av'], T2['cava'])
        C2["aaav"] += scale * -1.000 * einsum('iu,ivwa->uvwa', F['ca'], T2['caav'])
        C2["aaav"] += scale * -1.000 * einsum('iu,ivaw->vuwa', F['ca'], T2['cava'])
        C2["aaav"] += scale * -1.000 * einsum('ia,iuvw->wvua', F['cv'], T2['caaa'])
        C2["aaav"] += scale * +1.000 * einsum('ua,vwab->vwub', F['av'], T2['aavv'])
        C2["aavv"] += scale * -1.000 * einsum('iu,ivab->uvab', F['ca'], T2['cavv'])
        C2["aavv"] += scale * -1.000 * einsum('iu,ivab->vuba', F['ca'], T2['cavv'])
        C2["aavv"] += scale * +1.000 * einsum('ua,vwub->vwab', F['av'], T2['aaav'])
        C2["aavv"] += scale * +1.000 * einsum('ua,vwub->wvba', F['av'], T2['aaav'])

    @staticmethod
    def H2_T1_C2(C2, V, T1, cumulants, scale=1.0):
        # 36 lines

        C2["ccaa"] += scale * +1.000 * einsum('ijua,va->jivu', V['ccav'], T1['av'])
        C2["ccaa"] += scale * +1.000 * einsum('ijua,va->ijuv', V['ccav'], T1['av'])
        C2["ccaa"] += scale * +1.000 * einsum('iuvw,ju->jiwv', V['caaa'], T1['ca'])
        C2["ccaa"] += scale * +1.000 * einsum('iuvw,ju->ijvw', V['caaa'], T1['ca'])
        C2["ccav"] += scale * -1.000 * einsum('ijuv,ua->jiva', V['ccaa'], T1['av'])
        C2["ccav"] += scale * +1.000 * einsum('ijab,ua->ijub', V['ccvv'], T1['av'])
        C2["ccav"] += scale * +1.000 * einsum('iuva,ju->ijva', V['caav'], T1['ca'])
        C2["ccav"] += scale * +1.000 * einsum('iuav,ju->jiva', V['cava'], T1['ca'])
        C2["ccvv"] += scale * -1.000 * einsum('ijua,ub->ijba', V['ccav'], T1['av'])
        C2["ccvv"] += scale * -1.000 * einsum('ijua,ub->jiab', V['ccav'], T1['av'])
        C2["ccvv"] += scale * +1.000 * einsum('iuab,ju->jiba', V['cavv'], T1['ca'])
        C2["ccvv"] += scale * +1.000 * einsum('iuab,ju->ijab', V['cavv'], T1['ca'])
        C2["caaa"] += scale * -1.000 * einsum('ijuv,iw->jwvu', V['ccaa'], T1['ca'])
        C2["caaa"] += scale * +1.000 * einsum('iuva,wa->iuvw', V['caav'], T1['av'])
        C2["caaa"] += scale * +1.000 * einsum('iuav,wa->iuwv', V['cava'], T1['av'])
        C2["caaa"] += scale * +1.000 * einsum('uvwa,ia->iwvu', V['aaav'], T1['cv'])
        C2["caav"] += scale * -1.000 * einsum('ijua,jv->ivua', V['ccav'], T1['ca'])
        C2["caav"] += scale * -1.000 * einsum('iuvw,wa->iuva', V['caaa'], T1['av'])
        C2["caav"] += scale * +1.000 * einsum('iuab,va->iuvb', V['cavv'], T1['av'])
        C2["caav"] += scale * +1.000 * einsum('uvwa,iu->ivwa', V['aaav'], T1['ca'])
        C2["cava"] += scale * -1.000 * einsum('ijua,iv->jvau', V['ccav'], T1['ca'])
        C2["cava"] += scale * -1.000 * einsum('iuvw,va->iuaw', V['caaa'], T1['av'])
        C2["cava"] += scale * +1.000 * einsum('iuab,vb->iuav', V['cavv'], T1['av'])
        C2["cava"] += scale * +1.000 * einsum('uvwa,iv->iuaw', V['aaav'], T1['ca'])
        C2["cavv"] += scale * -1.000 * einsum('ijab,iu->juba', V['ccvv'], T1['ca'])
        C2["cavv"] += scale * -1.000 * einsum('iuva,vb->iuba', V['caav'], T1['av'])
        C2["cavv"] += scale * -1.000 * einsum('iuav,vb->iuab', V['cava'], T1['av'])
        C2["cavv"] += scale * +1.000 * einsum('uvab,iu->ivab', V['aavv'], T1['ca'])
        C2["aaav"] += scale * -1.000 * einsum('iuvw,ia->wvua', V['caaa'], T1['cv'])
        C2["aaav"] += scale * -1.000 * einsum('iuva,iw->wuva', V['caav'], T1['ca'])
        C2["aaav"] += scale * -1.000 * einsum('iuav,iw->uwva', V['cava'], T1['ca'])
        C2["aaav"] += scale * +1.000 * einsum('uvab,wa->uvwb', V['aavv'], T1['av'])
        C2["aavv"] += scale * -1.000 * einsum('iuab,iv->vuab', V['cavv'], T1['ca'])
        C2["aavv"] += scale * -1.000 * einsum('iuab,iv->uvba', V['cavv'], T1['ca'])
        C2["aavv"] += scale * -1.000 * einsum('uvwa,wb->uvba', V['aaav'], T1['av'])
        C2["aavv"] += scale * -1.000 * einsum('uvwa,wb->vuab', V['aaav'], T1['av'])

    @staticmethod
    def H2_T2_C2(C2, V, T2, S2, cumulants, scale=1.0):
        # 214 lines

        g1 = cumulants['gamma1']
        e1 = cumulants['eta1']

        C2["ccaa"] += scale * +1.000 * einsum('ijua,vwua->ijvw', V['ccav'], T2['aaav'])
        C2["ccaa"] += scale * +1.000 * einsum('ijua,vwua->jiwv', V['ccav'], T2['aaav'])
        C2["ccaa"] += scale * -0.500 * einsum('ijua,vwxa,xu->ijvw', V['ccav'], T2['aaav'], g1)
        C2["ccaa"] += scale * -0.500 * einsum('ijua,vwxa,xu->jiwv', V['ccav'], T2['aaav'], g1)
        C2["ccaa"] += scale * +1.000 * einsum('ijab,uvab->ijuv', V['ccvv'], T2['aavv'])
        C2["ccaa"] += scale * +0.500 * einsum('iuvw,jxyu,wx->ijvy', V['caaa'], S2['caaa'], g1)
        C2["ccaa"] += scale * +0.500 * einsum('iuvw,jxyu,wx->jiyv', V['caaa'], S2['caaa'], g1)
        C2["ccaa"] += scale * -0.500 * einsum('iuvw,jwxy,yu->ijvx', V['caaa'], S2['caaa'], g1)
        C2["ccaa"] += scale * -0.500 * einsum('iuvw,jwxy,yu->jixv', V['caaa'], S2['caaa'], g1)
        C2["ccaa"] += scale * -0.500 * einsum('iuvw,jxyu,vx->ijwy', V['caaa'], T2['caaa'], g1)
        C2["ccaa"] += scale * -0.500 * einsum('iuvw,jxyu,vx->jiyw', V['caaa'], T2['caaa'], g1)
        C2["ccaa"] += scale * +0.500 * einsum('iuvw,jvxy,yu->ijwx', V['caaa'], T2['caaa'], g1)
        C2["ccaa"] += scale * +0.500 * einsum('iuvw,jvxy,yu->jixw', V['caaa'], T2['caaa'], g1)
        C2["ccaa"] += scale * -0.500 * einsum('iuvw,jxuy,vx->jiwy', V['caaa'], T2['caaa'], g1)
        C2["ccaa"] += scale * -0.500 * einsum('iuvw,jxuy,vx->ijyw', V['caaa'], T2['caaa'], g1)
        C2["ccaa"] += scale * +0.500 * einsum('iuvw,jvxy,xu->jiwy', V['caaa'], T2['caaa'], g1)
        C2["ccaa"] += scale * +0.500 * einsum('iuvw,jvxy,xu->ijyw', V['caaa'], T2['caaa'], g1)
        C2["ccaa"] += scale * +1.000 * einsum('uvwa,ijwa->ijuv', V['aaav'], T2['ccav'])
        C2["ccaa"] += scale * +1.000 * einsum('uvwa,ijwa->jivu', V['aaav'], T2['ccav'])
        C2["ccaa"] += scale * -0.500 * einsum('uvwa,ijxa,xw->ijuv', V['aaav'], T2['ccav'], g1)
        C2["ccaa"] += scale * -0.500 * einsum('uvwa,ijxa,xw->jivu', V['aaav'], T2['ccav'], g1)
        C2["ccaa"] += scale * +1.000 * einsum('uvab,ijab->ijuv', V['aavv'], T2['ccvv'])
        C2["ccav"] += scale * +1.000 * einsum('ijuv,uvwa->ijwa', V['ccaa'], T2['aaav'])
        C2["ccav"] += scale * -0.500 * einsum('ijuv,wvxa,uw->ijxa', V['ccaa'], T2['aaav'], e1)
        C2["ccav"] += scale * -0.500 * einsum('ijuv,vwxa,uw->jixa', V['ccaa'], T2['aaav'], e1)
        C2["ccav"] += scale * +0.500 * einsum('iuvw,jxau,wx->ijva', V['caaa'], S2['cava'], g1)
        C2["ccav"] += scale * -0.500 * einsum('iuvw,jwax,xu->ijva', V['caaa'], S2['cava'], g1)
        C2["ccav"] += scale * -0.500 * einsum('iuvw,jxua,vx->jiwa', V['caaa'], T2['caav'], g1)
        C2["ccav"] += scale * +0.500 * einsum('iuvw,jvxa,xu->jiwa', V['caaa'], T2['caav'], g1)
        C2["ccav"] += scale * -0.500 * einsum('iuvw,jxau,vx->ijwa', V['caaa'], T2['cava'], g1)
        C2["ccav"] += scale * +0.500 * einsum('iuvw,jvax,xu->ijwa', V['caaa'], T2['cava'], g1)
        C2["ccav"] += scale * -0.500 * einsum('iuva,jwxu,vw->jixa', V['caav'], T2['caaa'], g1)
        C2["ccav"] += scale * +0.500 * einsum('iuva,jvwx,xu->jiwa', V['caav'], T2['caaa'], g1)
        C2["ccav"] += scale * -0.500 * einsum('iuva,jwux,vw->ijxa', V['caav'], T2['caaa'], g1)
        C2["ccav"] += scale * +0.500 * einsum('iuva,jvwx,wu->ijxa', V['caav'], T2['caaa'], g1)
        C2["ccav"] += scale * +0.500 * einsum('iuav,jwxu,vw->jixa', V['cava'], S2['caaa'], g1)
        C2["ccav"] += scale * -0.500 * einsum('iuav,jvwx,xu->jiwa', V['cava'], S2['caaa'], g1)
        C2["ccav"] += scale * +1.000 * einsum('uvwa,ijuv->ijwa', V['aaav'], T2['ccaa'])
        C2["ccav"] += scale * -0.500 * einsum('uvwa,ijxv,xu->ijwa', V['aaav'], T2['ccaa'], g1)
        C2["ccav"] += scale * -0.500 * einsum('uvwa,ijxu,xv->jiwa', V['aaav'], T2['ccaa'], g1)
        C2["ccvv"] += scale * +1.000 * einsum('ijuv,uvab->ijab', V['ccaa'], T2['aavv'])
        C2["ccvv"] += scale * -0.500 * einsum('ijuv,wvab,uw->ijab', V['ccaa'], T2['aavv'], e1)
        C2["ccvv"] += scale * -0.500 * einsum('ijuv,wvab,uw->jiba', V['ccaa'], T2['aavv'], e1)
        C2["ccvv"] += scale * -0.500 * einsum('iuva,jwub,vw->jiab', V['caav'], T2['caav'], g1)
        C2["ccvv"] += scale * -0.500 * einsum('iuva,jwub,vw->ijba', V['caav'], T2['caav'], g1)
        C2["ccvv"] += scale * +0.500 * einsum('iuva,jvwb,wu->jiab', V['caav'], T2['caav'], g1)
        C2["ccvv"] += scale * +0.500 * einsum('iuva,jvwb,wu->ijba', V['caav'], T2['caav'], g1)
        C2["ccvv"] += scale * -0.500 * einsum('iuva,jwbu,vw->ijab', V['caav'], T2['cava'], g1)
        C2["ccvv"] += scale * -0.500 * einsum('iuva,jwbu,vw->jiba', V['caav'], T2['cava'], g1)
        C2["ccvv"] += scale * +0.500 * einsum('iuva,jvbw,wu->ijab', V['caav'], T2['cava'], g1)
        C2["ccvv"] += scale * +0.500 * einsum('iuva,jvbw,wu->jiba', V['caav'], T2['cava'], g1)
        C2["ccvv"] += scale * +0.500 * einsum('iuav,jwbu,vw->ijab', V['cava'], S2['cava'], g1)
        C2["ccvv"] += scale * +0.500 * einsum('iuav,jwbu,vw->jiba', V['cava'], S2['cava'], g1)
        C2["ccvv"] += scale * -0.500 * einsum('iuav,jvbw,wu->ijab', V['cava'], S2['cava'], g1)
        C2["ccvv"] += scale * -0.500 * einsum('iuav,jvbw,wu->jiba', V['cava'], S2['cava'], g1)
        C2["ccvv"] += scale * +1.000 * einsum('uvab,ijuv->ijab', V['aavv'], T2['ccaa'])
        C2["ccvv"] += scale * -0.500 * einsum('uvab,ijwv,wu->ijab', V['aavv'], T2['ccaa'], g1)
        C2["ccvv"] += scale * -0.500 * einsum('uvab,ijwv,wu->jiba', V['aavv'], T2['ccaa'], g1)
        C2["caaa"] += scale * +1.000 * einsum('ijuv,iwux->jxvw', V['ccaa'], S2['caaa'])
        C2["caaa"] += scale * -0.500 * einsum('ijuv,iwxy,xu->jyvw', V['ccaa'], S2['caaa'], g1)
        C2["caaa"] += scale * -1.000 * einsum('ijuv,jwux->ixvw', V['ccaa'], T2['caaa'])
        C2["caaa"] += scale * -1.000 * einsum('ijuv,jwxu->ixwv', V['ccaa'], T2['caaa'])
        C2["caaa"] += scale * +0.500 * einsum('ijuv,jwxy,xu->iyvw', V['ccaa'], T2['caaa'], g1)
        C2["caaa"] += scale * +0.500 * einsum('ijuv,jwxy,yu->ixwv', V['ccaa'], T2['caaa'], g1)
        C2["caaa"] += scale * +1.000 * einsum('ijua,jvaw->iwuv', V['ccav'], S2['cava'])
        C2["caaa"] += scale * -1.000 * einsum('ijua,ivwa->jwvu', V['ccav'], T2['caav'])
        C2["caaa"] += scale * -1.000 * einsum('ijua,ivaw->jwuv', V['ccav'], T2['cava'])
        C2["caaa"] += scale * +1.000 * einsum('iuvw,ijvx->jwxu', V['caaa'], S2['ccaa'])
        C2["caaa"] += scale * -0.500 * einsum('iuvw,ijxy,xv->jwyu', V['caaa'], S2['ccaa'], g1)
        C2["caaa"] += scale * -1.000 * einsum('iuvw,ijwx->jvxu', V['caaa'], T2['ccaa'])
        C2["caaa"] += scale * -1.000 * einsum('iuvw,ijxw->jvux', V['caaa'], T2['ccaa'])
        C2["caaa"] += scale * +0.500 * einsum('iuvw,ijxy,xw->jvyu', V['caaa'], T2['ccaa'], g1)
        C2["caaa"] += scale * +0.500 * einsum('iuvw,ijxy,yw->jvux', V['caaa'], T2['ccaa'], g1)
        C2["caaa"] += scale * +0.500 * einsum('iuva,wxya,ux->iyvw', V['caav'], S2['aaav'], g1)
        C2["caaa"] += scale * -1.000 * einsum('iuva,jiwa->jvwu', V['caav'], T2['ccav'])
        C2["caaa"] += scale * -1.000 * einsum('iuva,ijwa->jvuw', V['caav'], T2['ccav'])
        C2["caaa"] += scale * +1.000 * einsum('iuva,wxva->iuwx', V['caav'], T2['aaav'])
        C2["caaa"] += scale * -0.500 * einsum('iuva,wxya,yv->iuwx', V['caav'], T2['aaav'], g1)
        C2["caaa"] += scale * +1.000 * einsum('iuav,jiwa->jvwu', V['cava'], S2['ccav'])
        C2["caaa"] += scale * +1.000 * einsum('iuav,wxva->iuxw', V['cava'], T2['aaav'])
        C2["caaa"] += scale * -0.500 * einsum('iuav,wxya,yv->iuxw', V['cava'], T2['aaav'], g1)
        C2["caaa"] += scale * -0.500 * einsum('iuav,wxya,ux->iyvw', V['cava'], T2['aaav'], g1)
        C2["caaa"] += scale * -0.500 * einsum('iuav,wxya,uw->iyxv', V['cava'], T2['aaav'], g1)
        C2["caaa"] += scale * +1.000 * einsum('iuab,vwab->iuvw', V['cavv'], T2['aavv'])
        C2["caaa"] += scale * +0.500 * einsum('uvwa,ixya,vx->iwyu', V['aaav'], S2['caav'], g1)
        C2["caaa"] += scale * +1.000 * einsum('uvwa,ixwa->ixuv', V['aaav'], T2['caav'])
        C2["caaa"] += scale * -0.500 * einsum('uvwa,ixya,yw->ixuv', V['aaav'], T2['caav'], g1)
        C2["caaa"] += scale * -0.500 * einsum('uvwa,ixya,ux->iwyv', V['aaav'], T2['caav'], g1)
        C2["caaa"] += scale * +1.000 * einsum('uvwa,ixaw->ixvu', V['aaav'], T2['cava'])
        C2["caaa"] += scale * -0.500 * einsum('uvwa,ixay,yw->ixvu', V['aaav'], T2['cava'], g1)
        C2["caaa"] += scale * -0.500 * einsum('uvwa,ixay,ux->iwvy', V['aaav'], T2['cava'], g1)
        C2["caaa"] += scale * +1.000 * einsum('uvab,iwab->iwuv', V['aavv'], T2['cavv'])
        C2["caav"] += scale * -1.000 * einsum('ijua,jvwu->iwva', V['ccav'], T2['caaa'])
        C2["caav"] += scale * +0.500 * einsum('ijua,jvwx,xu->iwva', V['ccav'], T2['caaa'], g1)
        C2["caav"] += scale * -1.000 * einsum('ijab,juva->ivub', V['ccvv'], T2['caav'])
        C2["caav"] += scale * +0.500 * einsum('iuvw,xyua,wx->iyva', V['caaa'], S2['aaav'], g1)
        C2["caav"] += scale * -0.500 * einsum('iuvw,wxya,yu->ixva', V['caaa'], S2['aaav'], g1)
        C2["caav"] += scale * -1.000 * einsum('iuvw,jiwa->jvua', V['caaa'], T2['ccav'])
        C2["caav"] += scale * +0.500 * einsum('iuvw,jixa,xw->jvua', V['caaa'], T2['ccav'], g1)
        C2["caav"] += scale * +1.000 * einsum('iuvw,vwxa->iuxa', V['caaa'], T2['aaav'])
        C2["caav"] += scale * -0.500 * einsum('iuvw,xwya,vx->iuya', V['caaa'], T2['aaav'], e1)
        C2["caav"] += scale * -0.500 * einsum('iuvw,vxya,wx->iuya', V['caaa'], T2['aaav'], e1)
        C2["caav"] += scale * -0.500 * einsum('iuvw,xyua,vx->iywa', V['caaa'], T2['aaav'], g1)
        C2["caav"] += scale * +0.500 * einsum('iuvw,vxya,yu->ixwa', V['caaa'], T2['aaav'], g1)
        C2["caav"] += scale * -1.000 * einsum('iuva,ijba->jvub', V['caav'], T2['ccvv'])
        C2["caav"] += scale * -0.500 * einsum('iuab,vwxa,uv->ixwb', V['cavv'], T2['aaav'], g1)
        C2["caav"] += scale * +0.500 * einsum('uvwa,ixyu,wx->ivya', V['aaav'], S2['caaa'], g1)
        C2["caav"] += scale * -0.500 * einsum('uvwa,iwxy,yu->ivxa', V['aaav'], S2['caaa'], g1)
        C2["caav"] += scale * +1.000 * einsum('uvwa,ixuv->ixwa', V['aaav'], T2['caaa'])
        C2["caav"] += scale * -0.500 * einsum('uvwa,ixuy,yv->ixwa', V['aaav'], T2['caaa'], g1)
        C2["caav"] += scale * -0.500 * einsum('uvwa,ixyv,yu->ixwa', V['aaav'], T2['caaa'], g1)
        C2["caav"] += scale * -0.500 * einsum('uvwa,ixyv,wx->iuya', V['aaav'], T2['caaa'], g1)
        C2["caav"] += scale * +0.500 * einsum('uvwa,iwxy,yv->iuxa', V['aaav'], T2['caaa'], g1)
        C2["caav"] += scale * -0.500 * einsum('uvwa,ixab,ux->iwvb', V['aaav'], T2['cavv'], g1)
        C2["cava"] += scale * +1.000 * einsum('ijua,ivuw->jwav', V['ccav'], S2['caaa'])
        C2["cava"] += scale * -0.500 * einsum('ijua,ivwx,wu->jxav', V['ccav'], S2['caaa'], g1)
        C2["cava"] += scale * -1.000 * einsum('ijua,jvuw->iwav', V['ccav'], T2['caaa'])
        C2["cava"] += scale * +0.500 * einsum('ijua,jvwx,wu->ixav', V['ccav'], T2['caaa'], g1)
        C2["cava"] += scale * +1.000 * einsum('ijab,iuav->jvbu', V['ccvv'], S2['cava'])
        C2["cava"] += scale * -1.000 * einsum('ijab,juav->ivbu', V['ccvv'], T2['cava'])
        C2["cava"] += scale * +1.000 * einsum('iuvw,ijva->jwau', V['caaa'], S2['ccav'])
        C2["cava"] += scale * -0.500 * einsum('iuvw,ijxa,xv->jwau', V['caaa'], S2['ccav'], g1)
        C2["cava"] += scale * -1.000 * einsum('iuvw,ijwa->jvau', V['caaa'], T2['ccav'])
        C2["cava"] += scale * +0.500 * einsum('iuvw,ijxa,xw->jvau', V['caaa'], T2['ccav'], g1)
        C2["cava"] += scale * +1.000 * einsum('iuvw,wvxa->iuax', V['caaa'], T2['aaav'])
        C2["cava"] += scale * -0.500 * einsum('iuvw,xvya,wx->iuay', V['caaa'], T2['aaav'], e1)
        C2["cava"] += scale * -0.500 * einsum('iuvw,wxya,vx->iuay', V['caaa'], T2['aaav'], e1)
        C2["cava"] += scale * -0.500 * einsum('iuvw,xyua,vy->ixaw', V['caaa'], T2['aaav'], g1)
        C2["cava"] += scale * +0.500 * einsum('iuvw,xvya,yu->ixaw', V['caaa'], T2['aaav'], g1)
        C2["cava"] += scale * -1.000 * einsum('iuva,ijab->jvbu', V['caav'], T2['ccvv'])
        C2["cava"] += scale * +1.000 * einsum('iuav,ijab->jvbu', V['cava'], S2['ccvv'])
        C2["cava"] += scale * +0.500 * einsum('iuab,vwxb,uw->ixav', V['cavv'], S2['aaav'], g1)
        C2["cava"] += scale * -0.500 * einsum('iuab,vwxa,uw->ixbv', V['cavv'], T2['aaav'], g1)
        C2["cava"] += scale * +0.500 * einsum('uvwa,ixba,vx->iwbu', V['aaav'], S2['cavv'], g1)
        C2["cava"] += scale * +1.000 * einsum('uvwa,ixvu->ixaw', V['aaav'], T2['caaa'])
        C2["cava"] += scale * -0.500 * einsum('uvwa,ixvy,yu->ixaw', V['aaav'], T2['caaa'], g1)
        C2["cava"] += scale * -0.500 * einsum('uvwa,ixyu,yv->ixaw', V['aaav'], T2['caaa'], g1)
        C2["cava"] += scale * -0.500 * einsum('uvwa,ixvy,wx->iuay', V['aaav'], T2['caaa'], g1)
        C2["cava"] += scale * +0.500 * einsum('uvwa,iwxy,xv->iuay', V['aaav'], T2['caaa'], g1)
        C2["cava"] += scale * -0.500 * einsum('uvwa,ixba,ux->iwbv', V['aaav'], T2['cavv'], g1)
        C2["cavv"] += scale * +1.000 * einsum('iuvw,vwab->iuab', V['caaa'], T2['aavv'])
        C2["cavv"] += scale * -0.500 * einsum('iuvw,xvab,wx->iuba', V['caaa'], T2['aavv'], e1)
        C2["cavv"] += scale * -0.500 * einsum('iuvw,xwab,vx->iuab', V['caaa'], T2['aavv'], e1)
        C2["cavv"] += scale * -0.500 * einsum('iuva,wxub,vw->ixab', V['caav'], T2['aaav'], g1)
        C2["cavv"] += scale * +0.500 * einsum('iuva,vwxb,xu->iwab', V['caav'], T2['aaav'], g1)
        C2["cavv"] += scale * -0.500 * einsum('iuva,wxub,vx->iwba', V['caav'], T2['aaav'], g1)
        C2["cavv"] += scale * +0.500 * einsum('iuva,wvxb,xu->iwba', V['caav'], T2['aaav'], g1)
        C2["cavv"] += scale * +0.500 * einsum('iuav,wxub,vw->ixab', V['cava'], S2['aaav'], g1)
        C2["cavv"] += scale * -0.500 * einsum('iuav,vwxb,xu->iwab', V['cava'], S2['aaav'], g1)
        C2["cavv"] += scale * +0.500 * einsum('uvwa,ixbu,wx->ivba', V['aaav'], S2['cava'], g1)
        C2["cavv"] += scale * -0.500 * einsum('uvwa,iwbx,xu->ivba', V['aaav'], S2['cava'], g1)
        C2["cavv"] += scale * -0.500 * einsum('uvwa,ixvb,wx->iuab', V['aaav'], T2['caav'], g1)
        C2["cavv"] += scale * +0.500 * einsum('uvwa,iwxb,xv->iuab', V['aaav'], T2['caav'], g1)
        C2["cavv"] += scale * -0.500 * einsum('uvwa,ixbv,wx->iuba', V['aaav'], T2['cava'], g1)
        C2["cavv"] += scale * +0.500 * einsum('uvwa,iwbx,xv->iuba', V['aaav'], T2['cava'], g1)
        C2["cavv"] += scale * +1.000 * einsum('uvab,iwuv->iwab', V['aavv'], T2['caaa'])
        C2["cavv"] += scale * -0.500 * einsum('uvab,iwvx,xu->iwba', V['aavv'], T2['caaa'], g1)
        C2["cavv"] += scale * -0.500 * einsum('uvab,iwxv,xu->iwab', V['aavv'], T2['caaa'], g1)
        C2["aaav"] += scale * +1.000 * einsum('ijuv,ijwa->uvwa', V['ccaa'], T2['ccav'])
        C2["aaav"] += scale * +1.000 * einsum('ijua,ijvw->vwua', V['ccav'], T2['ccaa'])
        C2["aaav"] += scale * +1.000 * einsum('iuvw,ixva->wxua', V['caaa'], S2['caav'])
        C2["aaav"] += scale * -0.500 * einsum('iuvw,ixya,yv->wxua', V['caaa'], S2['caav'], g1)
        C2["aaav"] += scale * +1.000 * einsum('iuvw,iuxa->vwxa', V['caaa'], T2['caav'])
        C2["aaav"] += scale * -1.000 * einsum('iuvw,ixwa->vxua', V['caaa'], T2['caav'])
        C2["aaav"] += scale * -0.500 * einsum('iuvw,ixya,ux->vwya', V['caaa'], T2['caav'], e1)
        C2["aaav"] += scale * +0.500 * einsum('iuvw,ixya,yw->vxua', V['caaa'], T2['caav'], g1)
        C2["aaav"] += scale * +1.000 * einsum('iuvw,iuax->wvxa', V['caaa'], T2['cava'])
        C2["aaav"] += scale * -1.000 * einsum('iuvw,ixaw->xvua', V['caaa'], T2['cava'])
        C2["aaav"] += scale * -0.500 * einsum('iuvw,ixay,ux->wvya', V['caaa'], T2['cava'], e1)
        C2["aaav"] += scale * +0.500 * einsum('iuvw,ixay,yw->xvua', V['caaa'], T2['cava'], g1)
        C2["aaav"] += scale * +1.000 * einsum('iuva,iwvx->xuwa', V['caav'], S2['caaa'])
        C2["aaav"] += scale * -0.500 * einsum('iuva,iwxy,xv->yuwa', V['caav'], S2['caaa'], g1)
        C2["aaav"] += scale * +1.000 * einsum('iuva,iuwx->wxva', V['caav'], T2['caaa'])
        C2["aaav"] += scale * -0.500 * einsum('iuva,iwxy,uw->xyva', V['caav'], T2['caaa'], e1)
        C2["aaav"] += scale * -1.000 * einsum('iuva,iwab->vwub', V['caav'], T2['cavv'])
        C2["aaav"] += scale * -1.000 * einsum('iuva,iwba->wvub', V['caav'], T2['cavv'])
        C2["aaav"] += scale * +1.000 * einsum('iuav,iwab->vwub', V['cava'], S2['cavv'])
        C2["aaav"] += scale * +1.000 * einsum('iuav,iuwx->xwva', V['cava'], T2['caaa'])
        C2["aaav"] += scale * -1.000 * einsum('iuav,iwvx->xuwa', V['cava'], T2['caaa'])
        C2["aaav"] += scale * -1.000 * einsum('iuav,iwxv->uxwa', V['cava'], T2['caaa'])
        C2["aaav"] += scale * -0.500 * einsum('iuav,iwxy,uw->yxva', V['cava'], T2['caaa'], e1)
        C2["aaav"] += scale * +0.500 * einsum('iuav,iwxy,xv->yuwa', V['cava'], T2['caaa'], g1)
        C2["aaav"] += scale * +0.500 * einsum('iuav,iwxy,yv->uxwa', V['cava'], T2['caaa'], g1)
        C2["aaav"] += scale * +1.000 * einsum('iuab,ivaw->wuvb', V['cavv'], S2['cava'])
        C2["aaav"] += scale * -1.000 * einsum('iuab,ivwb->uwva', V['cavv'], T2['caav'])
        C2["aaav"] += scale * -1.000 * einsum('iuab,ivbw->wuva', V['cavv'], T2['cava'])
        C2["aaav"] += scale * +0.500 * einsum('uvwa,xyab,vx->wyub', V['aaav'], S2['aavv'], g1)
        C2["aaav"] += scale * -0.500 * einsum('uvwa,xyab,ux->wyvb', V['aaav'], T2['aavv'], g1)
        C2["aaav"] += scale * -0.500 * einsum('uvwa,xyba,ux->ywvb', V['aaav'], T2['aavv'], g1)
        C2["aaav"] += scale * +0.500 * einsum('uvab,wxya,ux->yvwb', V['aavv'], S2['aaav'], g1)
        C2["aaav"] += scale * -0.500 * einsum('uvab,wxya,vx->yuwb', V['aavv'], T2['aaav'], g1)
        C2["aaav"] += scale * -0.500 * einsum('uvab,wxya,vw->uyxb', V['aavv'], T2['aaav'], g1)
        C2["aavv"] += scale * +1.000 * einsum('ijuv,ijab->uvab', V['ccaa'], T2['ccvv'])
        C2["aavv"] += scale * +1.000 * einsum('ijab,ijuv->uvab', V['ccvv'], T2['ccaa'])
        C2["aavv"] += scale * +1.000 * einsum('iuvw,iuab->wvba', V['caaa'], T2['cavv'])
        C2["aavv"] += scale * +1.000 * einsum('iuvw,iuab->vwab', V['caaa'], T2['cavv'])
        C2["aavv"] += scale * -0.500 * einsum('iuvw,ixab,ux->wvba', V['caaa'], T2['cavv'], e1)
        C2["aavv"] += scale * -0.500 * einsum('iuvw,ixab,ux->vwab', V['caaa'], T2['cavv'], e1)
        C2["aavv"] += scale * +1.000 * einsum('iuab,iuvw->wvba', V['cavv'], T2['caaa'])
        C2["aavv"] += scale * +1.000 * einsum('iuab,iuvw->vwab', V['cavv'], T2['caaa'])
        C2["aavv"] += scale * -0.500 * einsum('iuab,ivwx,uv->xwba', V['cavv'], T2['caaa'], e1)
        C2["aavv"] += scale * -0.500 * einsum('iuab,ivwx,uv->wxab', V['cavv'], T2['caaa'], e1)
        C2["aavv"] += scale * +0.500 * einsum('uvwa,xyub,wx->vyab', V['aaav'], S2['aaav'], g1)
        C2["aavv"] += scale * +0.500 * einsum('uvwa,xyub,wx->yvba', V['aaav'], S2['aaav'], g1)
        C2["aavv"] += scale * -0.500 * einsum('uvwa,wxyb,yu->vxab', V['aaav'], S2['aaav'], g1)
        C2["aavv"] += scale * -0.500 * einsum('uvwa,wxyb,yu->xvba', V['aaav'], S2['aaav'], g1)
        C2["aavv"] += scale * -0.500 * einsum('uvwa,xyvb,wx->uyab', V['aaav'], T2['aaav'], g1)
        C2["aavv"] += scale * -0.500 * einsum('uvwa,xyvb,wx->yuba', V['aaav'], T2['aaav'], g1)
        C2["aavv"] += scale * +0.500 * einsum('uvwa,wxyb,yv->uxab', V['aaav'], T2['aaav'], g1)
        C2["aavv"] += scale * +0.500 * einsum('uvwa,wxyb,yv->xuba', V['aaav'], T2['aaav'], g1)
        C2["aavv"] += scale * -0.500 * einsum('uvwa,xyvb,wy->xuab', V['aaav'], T2['aaav'], g1)
        C2["aavv"] += scale * -0.500 * einsum('uvwa,xyvb,wy->uxba', V['aaav'], T2['aaav'], g1)
        C2["aavv"] += scale * +0.500 * einsum('uvwa,xwyb,yv->xuab', V['aaav'], T2['aaav'], g1)
        C2["aavv"] += scale * +0.500 * einsum('uvwa,xwyb,yv->uxba', V['aaav'], T2['aaav'], g1)

    @staticmethod
    def H1_T1_C1_non_od(C1, F, T1, cumulants, scale=1.0):
        # 6 lines

        C1["ca"] += scale * -1.000 * einsum('ij,ju->iu', F['cc'], T1['ca'])
        C1["ca"] += scale * +1.000 * einsum('uv,iu->iv', F['aa'], T1['ca'])
        C1["cv"] += scale * -1.000 * einsum('ij,ja->ia', F['cc'], T1['cv'])
        C1["cv"] += scale * +1.000 * einsum('ab,ia->ib', F['vv'], T1['cv'])
        C1["av"] += scale * -1.000 * einsum('uv,va->ua', F['aa'], T1['av'])
        C1["av"] += scale * +1.000 * einsum('ab,ua->ub', F['vv'], T1['av'])

    @staticmethod
    def H1_T2_C1_non_od(C1, F, T2, cumulants, scale=1.0):
        # 12 lines

        g1 = cumulants['gamma1']

        C1["ca"] += scale * +1.000 * einsum('uv,iwxu,vw->ix', F['aa'], T2['caaa'], g1)
        C1["ca"] += scale * -0.500 * einsum('uv,iwux,vw->ix', F['aa'], T2['caaa'], g1)
        C1["ca"] += scale * -1.000 * einsum('uv,ivwx,xu->iw', F['aa'], T2['caaa'], g1)
        C1["ca"] += scale * +0.500 * einsum('uv,ivwx,wu->ix', F['aa'], T2['caaa'], g1)
        C1["cv"] += scale * -0.500 * einsum('uv,iwua,vw->ia', F['aa'], T2['caav'], g1)
        C1["cv"] += scale * +0.500 * einsum('uv,ivwa,wu->ia', F['aa'], T2['caav'], g1)
        C1["cv"] += scale * +1.000 * einsum('uv,iwau,vw->ia', F['aa'], T2['cava'], g1)
        C1["cv"] += scale * -1.000 * einsum('uv,ivaw,wu->ia', F['aa'], T2['cava'], g1)
        C1["av"] += scale * +1.000 * einsum('uv,wxua,vw->xa', F['aa'], T2['aaav'], g1)
        C1["av"] += scale * -0.500 * einsum('uv,wxua,vx->wa', F['aa'], T2['aaav'], g1)
        C1["av"] += scale * -1.000 * einsum('uv,vwxa,xu->wa', F['aa'], T2['aaav'], g1)
        C1["av"] += scale * +0.500 * einsum('uv,wvxa,xu->wa', F['aa'], T2['aaav'], g1)

    @staticmethod
    def H2_T1_C1_non_od(C1, V, T1, cumulants, scale=1.0):
        # 24 lines

        g1 = cumulants['gamma1']

        C1["ca"] += scale * -1.000 * einsum('iujv,ju->iv', V['caca'], T1['ca'])
        C1["ca"] += scale * +0.500 * einsum('iujv,jw,wu->iv', V['caca'], T1['ca'], g1)
        C1["ca"] += scale * -1.000 * einsum('iuja,ia->ju', V['cacv'], T1['cv'])
        C1["ca"] += scale * +2.000 * einsum('iuvj,ju->iv', V['caac'], T1['ca'])
        C1["ca"] += scale * -1.000 * einsum('iuvj,jw,wu->iv', V['caac'], T1['ca'], g1)
        C1["ca"] += scale * +2.000 * einsum('iuaj,ia->ju', V['cavc'], T1['cv'])
        C1["ca"] += scale * +1.000 * einsum('iauv,wa,vw->iu', V['cvaa'], T1['av'], g1)
        C1["ca"] += scale * -0.500 * einsum('iauv,wa,uw->iv', V['cvaa'], T1['av'], g1)
        C1["cv"] += scale * -1.000 * einsum('iuja,ju->ia', V['cacv'], T1['ca'])
        C1["cv"] += scale * +0.500 * einsum('iuja,jv,vu->ia', V['cacv'], T1['ca'], g1)
        C1["cv"] += scale * +2.000 * einsum('iuaj,ju->ia', V['cavc'], T1['ca'])
        C1["cv"] += scale * -1.000 * einsum('iuaj,jv,vu->ia', V['cavc'], T1['ca'], g1)
        C1["cv"] += scale * -1.000 * einsum('iajb,ja->ib', V['cvcv'], T1['cv'])
        C1["cv"] += scale * -0.500 * einsum('iaub,va,uv->ib', V['cvav'], T1['av'], g1)
        C1["cv"] += scale * +2.000 * einsum('iabj,ja->ib', V['cvvc'], T1['cv'])
        C1["cv"] += scale * +1.000 * einsum('iabu,va,uv->ib', V['cvva'], T1['av'], g1)
        C1["av"] += scale * +2.000 * einsum('iauv,iu->va', V['cvaa'], T1['ca'])
        C1["av"] += scale * -1.000 * einsum('iauv,iv->ua', V['cvaa'], T1['ca'])
        C1["av"] += scale * -1.000 * einsum('iauv,iw,wu->va', V['cvaa'], T1['ca'], g1)
        C1["av"] += scale * +0.500 * einsum('iauv,iw,wv->ua', V['cvaa'], T1['ca'], g1)
        C1["av"] += scale * -1.000 * einsum('iaub,ib->ua', V['cvav'], T1['cv'])
        C1["av"] += scale * +2.000 * einsum('iabu,ib->ua', V['cvva'], T1['cv'])
        C1["av"] += scale * -0.500 * einsum('uavb,wa,vw->ub', V['avav'], T1['av'], g1)
        C1["av"] += scale * +1.000 * einsum('uabv,wa,vw->ub', V['avva'], T1['av'], g1)

    @staticmethod
    def H2_T2_C1_non_od(C1, V, T2, S2, cumulants, scale=1.0):
        # 102 lines

        g1 = cumulants['gamma1']
        e1 = cumulants['eta1']
        l2 = cumulants['lambda2']

        C1["ca"] += scale * -0.500 * einsum('ijku,ijvw,wu->kv', V['ccca'], S2['ccaa'], e1)
        C1["ca"] += scale * -1.000 * einsum('ijka,ijua->ku', V['cccv'], S2['ccav'])
        C1["ca"] += scale * -0.500 * einsum('iujv,jvwx,xu->iw', V['caca'], S2['caaa'], e1)
        C1["ca"] += scale * +0.250 * einsum('iujv,jwxy,yu,vw->ix', V['caca'], S2['caaa'], e1, e1)
        C1["ca"] += scale * -0.500 * einsum('iujv,jwxy,vyuw->ix', V['caca'], S2['caaa'], l2)
        C1["ca"] += scale * +0.500 * einsum('iujv,jwxy,xyuw->iv', V['caca'], T2['caaa'], l2)
        C1["ca"] += scale * -1.000 * einsum('iuja,iuva->jv', V['cacv'], S2['caav'])
        C1["ca"] += scale * +0.500 * einsum('iuja,ivwa,uv->jw', V['cacv'], S2['caav'], e1)
        C1["ca"] += scale * -0.500 * einsum('iuvj,jvwx,wu->ix', V['caac'], S2['caaa'], e1)
        C1["ca"] += scale * +0.250 * einsum('iuvj,jwxy,vw,xu->iy', V['caac'], S2['caaa'], e1, e1)
        C1["ca"] += scale * +0.500 * einsum('iuvj,jwxy,vyuw->ix', V['caac'], T2['caaa'], l2)
        C1["ca"] += scale * +0.500 * einsum('iuvj,jwxy,vxwu->iy', V['caac'], T2['caaa'], l2)
        C1["ca"] += scale * -1.000 * einsum('iuvj,jwxy,xyuw->iv', V['caac'], T2['caaa'], l2)
        C1["ca"] += scale * -1.000 * einsum('iuaj,iuav->jv', V['cavc'], S2['cava'])
        C1["ca"] += scale * +0.500 * einsum('iuaj,ivaw,uv->jw', V['cavc'], S2['cava'], e1)
        C1["ca"] += scale * -1.000 * einsum('iauv,uvwa->iw', V['cvaa'], S2['aaav'])
        C1["ca"] += scale * +0.500 * einsum('iauv,wvxa,uw->ix', V['cvaa'], S2['aaav'], e1)
        C1["ca"] += scale * +0.500 * einsum('iauv,uwxa,vw->ix', V['cvaa'], S2['aaav'], e1)
        C1["ca"] += scale * -0.250 * einsum('iauv,wxya,uw,vx->iy', V['cvaa'], S2['aaav'], e1, e1)
        C1["ca"] += scale * -0.500 * einsum('iauv,wxya,uvwx->iy', V['cvaa'], T2['aaav'], l2)
        C1["ca"] += scale * +1.000 * einsum('iauv,wxya,vyxw->iu', V['cvaa'], T2['aaav'], l2)
        C1["ca"] += scale * -0.500 * einsum('iauv,wxya,uyxw->iv', V['cvaa'], T2['aaav'], l2)
        C1["ca"] += scale * +0.500 * einsum('uvwx,iyuv,xy->iw', V['aaaa'], S2['caaa'], g1)
        C1["ca"] += scale * +0.250 * einsum('uvwx,ixyz,zv,yu->iw', V['aaaa'], S2['caaa'], g1, g1)
        C1["ca"] += scale * -0.250 * einsum('uvwx,iyzv,zu,xy->iw', V['aaaa'], S2['caaa'], g1, g1)
        C1["ca"] += scale * -0.250 * einsum('uvwx,iyuz,zv,xy->iw', V['aaaa'], S2['caaa'], g1, g1)
        C1["ca"] += scale * +0.500 * einsum('uvwx,iyuz,xzvy->iw', V['aaaa'], S2['caaa'], l2)
        C1["ca"] += scale * +0.500 * einsum('uvwx,iyzu,wxyv->iz', V['aaaa'], S2['caaa'], l2)
        C1["ca"] += scale * -0.500 * einsum('uvwx,iwyz,zxuv->iy', V['aaaa'], S2['caaa'], l2)
        C1["ca"] += scale * +0.500 * einsum('uvwx,ixyz,yzuv->iw', V['aaaa'], T2['caaa'], l2)
        C1["ca"] += scale * -0.500 * einsum('uvwx,iyvz,xzuy->iw', V['aaaa'], T2['caaa'], l2)
        C1["ca"] += scale * -0.500 * einsum('uvwx,iyzv,xzyu->iw', V['aaaa'], T2['caaa'], l2)
        C1["cv"] += scale * -0.500 * einsum('ijku,jiva,vu->ka', V['ccca'], S2['ccav'], e1)
        C1["cv"] += scale * -1.000 * einsum('ijka,ijba->kb', V['cccv'], S2['ccvv'])
        C1["cv"] += scale * -0.500 * einsum('iujv,jvaw,wu->ia', V['caca'], S2['cava'], e1)
        C1["cv"] += scale * +0.250 * einsum('iujv,jwax,xu,vw->ia', V['caca'], S2['cava'], e1, e1)
        C1["cv"] += scale * -0.500 * einsum('iujv,jwax,vxuw->ia', V['caca'], S2['cava'], l2)
        C1["cv"] += scale * -1.000 * einsum('iuja,iuba->jb', V['cacv'], S2['cavv'])
        C1["cv"] += scale * +0.500 * einsum('iuja,ivba,uv->jb', V['cacv'], S2['cavv'], e1)
        C1["cv"] += scale * +0.500 * einsum('iuja,jvwx,wxuv->ia', V['cacv'], T2['caaa'], l2)
        C1["cv"] += scale * -0.500 * einsum('iuvj,jvwa,wu->ia', V['caac'], S2['caav'], e1)
        C1["cv"] += scale * +0.250 * einsum('iuvj,jwxa,vw,xu->ia', V['caac'], S2['caav'], e1, e1)
        C1["cv"] += scale * +0.500 * einsum('iuvj,jwxa,vxwu->ia', V['caac'], T2['caav'], l2)
        C1["cv"] += scale * +0.500 * einsum('iuvj,jwax,vxuw->ia', V['caac'], T2['cava'], l2)
        C1["cv"] += scale * -1.000 * einsum('iuaj,iuab->jb', V['cavc'], S2['cavv'])
        C1["cv"] += scale * +0.500 * einsum('iuaj,ivab,uv->jb', V['cavc'], S2['cavv'], e1)
        C1["cv"] += scale * -1.000 * einsum('iuaj,jvwx,wxuv->ia', V['cavc'], T2['caaa'], l2)
        C1["cv"] += scale * +1.000 * einsum('iauv,jivu->ja', V['cvaa'], S2['ccaa'])
        C1["cv"] += scale * -0.500 * einsum('iauv,jiwu,wv->ja', V['cvaa'], S2['ccaa'], g1)
        C1["cv"] += scale * -0.500 * einsum('iauv,ijwv,wu->ja', V['cvaa'], S2['ccaa'], g1)
        C1["cv"] += scale * +0.250 * einsum('iauv,jiwx,xu,wv->ja', V['cvaa'], S2['ccaa'], g1, g1)
        C1["cv"] += scale * -1.000 * einsum('iauv,uvba->ib', V['cvaa'], S2['aavv'])
        C1["cv"] += scale * +0.500 * einsum('iauv,wvba,uw->ib', V['cvaa'], S2['aavv'], e1)
        C1["cv"] += scale * +0.500 * einsum('iauv,uwba,vw->ib', V['cvaa'], S2['aavv'], e1)
        C1["cv"] += scale * -0.250 * einsum('iauv,wxba,uw,vx->ib', V['cvaa'], S2['aavv'], e1, e1)
        C1["cv"] += scale * +0.500 * einsum('iauv,jiwx,wxvu->ja', V['cvaa'], T2['ccaa'], l2)
        C1["cv"] += scale * -0.500 * einsum('iauv,wxba,uvwx->ib', V['cvaa'], T2['aavv'], l2)
        C1["cv"] += scale * +1.000 * einsum('iaub,ijub->ja', V['cvav'], S2['ccav'])
        C1["cv"] += scale * -0.500 * einsum('iaub,ijvb,vu->ja', V['cvav'], S2['ccav'], g1)
        C1["cv"] += scale * -0.500 * einsum('iaub,vwxa,uxwv->ib', V['cvav'], T2['aaav'], l2)
        C1["cv"] += scale * +1.000 * einsum('iabu,jiub->ja', V['cvva'], S2['ccav'])
        C1["cv"] += scale * -0.500 * einsum('iabu,jivb,vu->ja', V['cvva'], S2['ccav'], g1)
        C1["cv"] += scale * +1.000 * einsum('iabu,vwxa,uxwv->ib', V['cvva'], T2['aaav'], l2)
        C1["cv"] += scale * +0.500 * einsum('uvwx,iyau,wxyv->ia', V['aaaa'], S2['cava'], l2)
        C1["cv"] += scale * -0.500 * einsum('uvwx,iway,yxuv->ia', V['aaaa'], S2['cava'], l2)
        C1["cv"] += scale * +0.500 * einsum('uavb,iwau,vw->ib', V['avav'], S2['cava'], g1)
        C1["cv"] += scale * -0.250 * einsum('uavb,iwax,xu,vw->ib', V['avav'], S2['cava'], g1, g1)
        C1["cv"] += scale * +0.500 * einsum('uavb,iwax,vxuw->ib', V['avav'], S2['cava'], l2)
        C1["cv"] += scale * +0.500 * einsum('uabv,iwua,vw->ib', V['avva'], S2['caav'], g1)
        C1["cv"] += scale * -0.250 * einsum('uabv,iwxa,xu,vw->ib', V['avva'], S2['caav'], g1, g1)
        C1["cv"] += scale * -0.500 * einsum('uabv,iwxa,vxwu->ib', V['avva'], T2['caav'], l2)
        C1["cv"] += scale * -0.500 * einsum('uabv,iwax,vxuw->ib', V['avva'], T2['cava'], l2)
        C1["av"] += scale * +1.000 * einsum('iauv,iwuv->wa', V['cvaa'], S2['caaa'])
        C1["av"] += scale * -0.500 * einsum('iauv,iwux,xv->wa', V['cvaa'], S2['caaa'], g1)
        C1["av"] += scale * -0.500 * einsum('iauv,iwxv,xu->wa', V['cvaa'], S2['caaa'], g1)
        C1["av"] += scale * +0.250 * einsum('iauv,iwxy,xu,yv->wa', V['cvaa'], S2['caaa'], g1, g1)
        C1["av"] += scale * +0.500 * einsum('iauv,iwxy,yxvu->wa', V['cvaa'], T2['caaa'], l2)
        C1["av"] += scale * -1.000 * einsum('iauv,iwxy,xyuw->va', V['cvaa'], T2['caaa'], l2)
        C1["av"] += scale * +0.500 * einsum('iauv,iwxy,xyvw->ua', V['cvaa'], T2['caaa'], l2)
        C1["av"] += scale * +1.000 * einsum('iaub,ivub->va', V['cvav'], S2['caav'])
        C1["av"] += scale * -0.500 * einsum('iaub,ivwb,wu->va', V['cvav'], S2['caav'], g1)
        C1["av"] += scale * +1.000 * einsum('iabu,ivbu->va', V['cvva'], S2['cava'])
        C1["av"] += scale * -0.500 * einsum('iabu,ivbw,wu->va', V['cvva'], S2['cava'], g1)
        C1["av"] += scale * -0.500 * einsum('uvwx,xwya,yv->ua', V['aaaa'], S2['aaav'], e1)
        C1["av"] += scale * -0.250 * einsum('uvwx,yzva,wz,xy->ua', V['aaaa'], S2['aaav'], e1, e1)
        C1["av"] += scale * +0.250 * einsum('uvwx,xyza,wy,zv->ua', V['aaaa'], S2['aaav'], e1, e1)
        C1["av"] += scale * +0.250 * einsum('uvwx,ywza,zv,xy->ua', V['aaaa'], S2['aaav'], e1, e1)
        C1["av"] += scale * -0.500 * einsum('uvwx,ywza,xzvy->ua', V['aaaa'], S2['aaav'], l2)
        C1["av"] += scale * +0.500 * einsum('uvwx,yzua,wxyv->za', V['aaaa'], S2['aaav'], l2)
        C1["av"] += scale * -0.500 * einsum('uvwx,wyza,zxuv->ya', V['aaaa'], S2['aaav'], l2)
        C1["av"] += scale * -0.500 * einsum('uvwx,yzva,wxzy->ua', V['aaaa'], T2['aaav'], l2)
        C1["av"] += scale * +0.500 * einsum('uvwx,yxza,wzvy->ua', V['aaaa'], T2['aaav'], l2)
        C1["av"] += scale * +0.500 * einsum('uvwx,xyza,wzyv->ua', V['aaaa'], T2['aaav'], l2)
        C1["av"] += scale * +0.500 * einsum('uavb,wxua,vw->xb', V['avav'], S2['aaav'], g1)
        C1["av"] += scale * -0.250 * einsum('uavb,wxya,yu,vw->xb', V['avav'], S2['aaav'], g1, g1)
        C1["av"] += scale * +0.500 * einsum('uavb,wxya,vyuw->xb', V['avav'], S2['aaav'], l2)
        C1["av"] += scale * -0.500 * einsum('uavb,wxya,vyxw->ub', V['avav'], T2['aaav'], l2)
        C1["av"] += scale * +0.500 * einsum('uabv,wxua,vx->wb', V['avva'], S2['aaav'], g1)
        C1["av"] += scale * -0.250 * einsum('uabv,wxya,yu,vx->wb', V['avva'], S2['aaav'], g1, g1)
        C1["av"] += scale * -0.500 * einsum('uabv,wxya,vyuw->xb', V['avva'], T2['aaav'], l2)
        C1["av"] += scale * -0.500 * einsum('uabv,wxya,vyxu->wb', V['avva'], T2['aaav'], l2)
        C1["av"] += scale * +1.000 * einsum('uabv,wxya,vyxw->ub', V['avva'], T2['aaav'], l2)

    @staticmethod
    def H1_T2_C2_non_od(C2, F, T2, cumulants, scale=1.0):
        # 36 lines

        C2["ccaa"] += scale * -1.000 * einsum('ij,jkuv->ikuv', F['cc'], T2['ccaa'])
        C2["ccaa"] += scale * -1.000 * einsum('ij,jkuv->kivu', F['cc'], T2['ccaa'])
        C2["ccaa"] += scale * +1.000 * einsum('uv,ijuw->ijvw', F['aa'], T2['ccaa'])
        C2["ccaa"] += scale * +1.000 * einsum('uv,ijuw->jiwv', F['aa'], T2['ccaa'])
        C2["ccav"] += scale * -1.000 * einsum('ij,jkua->ikua', F['cc'], T2['ccav'])
        C2["ccav"] += scale * -1.000 * einsum('ij,kjua->kiua', F['cc'], T2['ccav'])
        C2["ccav"] += scale * +1.000 * einsum('uv,ijua->ijva', F['aa'], T2['ccav'])
        C2["ccav"] += scale * +1.000 * einsum('ab,ijua->ijub', F['vv'], T2['ccav'])
        C2["ccvv"] += scale * -1.000 * einsum('ij,jkab->ikab', F['cc'], T2['ccvv'])
        C2["ccvv"] += scale * -1.000 * einsum('ij,jkab->kiba', F['cc'], T2['ccvv'])
        C2["ccvv"] += scale * +1.000 * einsum('ab,ijac->ijbc', F['vv'], T2['ccvv'])
        C2["ccvv"] += scale * +1.000 * einsum('ab,ijac->jicb', F['vv'], T2['ccvv'])
        C2["caaa"] += scale * -1.000 * einsum('ij,juvw->iuvw', F['cc'], T2['caaa'])
        C2["caaa"] += scale * +1.000 * einsum('uv,iwxu->iwxv', F['aa'], T2['caaa'])
        C2["caaa"] += scale * +1.000 * einsum('uv,iwux->iwvx', F['aa'], T2['caaa'])
        C2["caaa"] += scale * -1.000 * einsum('uv,ivwx->iuwx', F['aa'], T2['caaa'])
        C2["caav"] += scale * -1.000 * einsum('ij,juva->iuva', F['cc'], T2['caav'])
        C2["caav"] += scale * +1.000 * einsum('uv,iwua->iwva', F['aa'], T2['caav'])
        C2["caav"] += scale * -1.000 * einsum('uv,ivwa->iuwa', F['aa'], T2['caav'])
        C2["caav"] += scale * +1.000 * einsum('ab,iuva->iuvb', F['vv'], T2['caav'])
        C2["cava"] += scale * -1.000 * einsum('ij,juav->iuav', F['cc'], T2['cava'])
        C2["cava"] += scale * +1.000 * einsum('uv,iwau->iwav', F['aa'], T2['cava'])
        C2["cava"] += scale * -1.000 * einsum('uv,ivaw->iuaw', F['aa'], T2['cava'])
        C2["cava"] += scale * +1.000 * einsum('ab,iuav->iubv', F['vv'], T2['cava'])
        C2["cavv"] += scale * -1.000 * einsum('ij,juab->iuab', F['cc'], T2['cavv'])
        C2["cavv"] += scale * -1.000 * einsum('uv,ivab->iuab', F['aa'], T2['cavv'])
        C2["cavv"] += scale * +1.000 * einsum('ab,iuca->iucb', F['vv'], T2['cavv'])
        C2["cavv"] += scale * +1.000 * einsum('ab,iuac->iubc', F['vv'], T2['cavv'])
        C2["aaav"] += scale * +1.000 * einsum('uv,wxua->wxva', F['aa'], T2['aaav'])
        C2["aaav"] += scale * -1.000 * einsum('uv,vwxa->uwxa', F['aa'], T2['aaav'])
        C2["aaav"] += scale * -1.000 * einsum('uv,wvxa->wuxa', F['aa'], T2['aaav'])
        C2["aaav"] += scale * +1.000 * einsum('ab,uvwa->uvwb', F['vv'], T2['aaav'])
        C2["aavv"] += scale * -1.000 * einsum('uv,vwab->uwab', F['aa'], T2['aavv'])
        C2["aavv"] += scale * -1.000 * einsum('uv,vwab->wuba', F['aa'], T2['aavv'])
        C2["aavv"] += scale * +1.000 * einsum('ab,uvac->uvbc', F['vv'], T2['aavv'])
        C2["aavv"] += scale * +1.000 * einsum('ab,uvac->vucb', F['vv'], T2['aavv'])

    @staticmethod
    def H2_T1_C2_non_od(C2, V, T1, cumulants, scale=1.0):
        # 30 lines

        C2["ccaa"] += scale * -1.000 * einsum('ijku,kv->ijvu', V['ccca'], T1['ca'])
        C2["ccaa"] += scale * -1.000 * einsum('ijku,kv->jiuv', V['ccca'], T1['ca'])
        C2["ccaa"] += scale * +1.000 * einsum('iauv,ja->jivu', V['cvaa'], T1['cv'])
        C2["ccaa"] += scale * +1.000 * einsum('iauv,ja->ijuv', V['cvaa'], T1['cv'])
        C2["ccav"] += scale * -1.000 * einsum('ijku,ka->jiua', V['ccca'], T1['cv'])
        C2["ccav"] += scale * -1.000 * einsum('ijka,ku->ijua', V['cccv'], T1['ca'])
        C2["ccav"] += scale * +1.000 * einsum('iaub,ja->ijub', V['cvav'], T1['cv'])
        C2["ccav"] += scale * +1.000 * einsum('iabu,ja->jiub', V['cvva'], T1['cv'])
        C2["ccvv"] += scale * -1.000 * einsum('ijka,kb->ijba', V['cccv'], T1['cv'])
        C2["ccvv"] += scale * -1.000 * einsum('ijka,kb->jiab', V['cccv'], T1['cv'])
        C2["caaa"] += scale * -1.000 * einsum('iujv,jw->iuwv', V['caca'], T1['ca'])
        C2["caaa"] += scale * -1.000 * einsum('iuvj,jw->iuvw', V['caac'], T1['ca'])
        C2["caaa"] += scale * +1.000 * einsum('iauv,wa->iwuv', V['cvaa'], T1['av'])
        C2["caaa"] += scale * +1.000 * einsum('uvwx,iu->ivwx', V['aaaa'], T1['ca'])
        C2["caav"] += scale * -1.000 * einsum('iuja,jv->iuva', V['cacv'], T1['ca'])
        C2["caav"] += scale * -1.000 * einsum('iuvj,ja->iuva', V['caac'], T1['cv'])
        C2["caav"] += scale * +1.000 * einsum('iaub,va->ivub', V['cvav'], T1['av'])
        C2["caav"] += scale * +1.000 * einsum('uabv,ia->iuvb', V['avva'], T1['cv'])
        C2["cava"] += scale * -1.000 * einsum('iujv,ja->iuav', V['caca'], T1['cv'])
        C2["cava"] += scale * -1.000 * einsum('iuaj,jv->iuav', V['cavc'], T1['ca'])
        C2["cava"] += scale * +1.000 * einsum('iabu,va->ivbu', V['cvva'], T1['av'])
        C2["cava"] += scale * +1.000 * einsum('uavb,ia->iubv', V['avav'], T1['cv'])
        C2["cavv"] += scale * -1.000 * einsum('iuja,jb->iuba', V['cacv'], T1['cv'])
        C2["cavv"] += scale * -1.000 * einsum('iuaj,jb->iuab', V['cavc'], T1['cv'])
        C2["aaav"] += scale * -1.000 * einsum('iauv,iw->uvwa', V['cvaa'], T1['ca'])
        C2["aaav"] += scale * -1.000 * einsum('uvwx,wa->vuxa', V['aaaa'], T1['av'])
        C2["aaav"] += scale * +1.000 * einsum('uavb,wa->uwvb', V['avav'], T1['av'])
        C2["aaav"] += scale * +1.000 * einsum('uabv,wa->wuvb', V['avva'], T1['av'])
        C2["aavv"] += scale * -1.000 * einsum('iauv,ib->uvba', V['cvaa'], T1['cv'])
        C2["aavv"] += scale * -1.000 * einsum('iauv,ib->vuab', V['cvaa'], T1['cv'])

    @staticmethod
    def H2_T2_C2_non_od(C2, V, T2, S2, cumulants, scale=1.0):
        # 261 lines

        g1 = cumulants['gamma1']
        e1 = cumulants['eta1']

        C2["ccaa"] += scale * +1.000 * einsum('ijkl,kluv->ijuv', V['cccc'], T2['ccaa'])
        C2["ccaa"] += scale * +1.000 * einsum('ijku,kuvw->jiwv', V['ccca'], T2['caaa'])
        C2["ccaa"] += scale * +1.000 * einsum('ijku,kuvw->ijvw', V['ccca'], T2['caaa'])
        C2["ccaa"] += scale * -0.500 * einsum('ijku,kvwx,uv->jixw', V['ccca'], T2['caaa'], e1)
        C2["ccaa"] += scale * -0.500 * einsum('ijku,kvwx,uv->ijwx', V['ccca'], T2['caaa'], e1)
        C2["ccaa"] += scale * -1.000 * einsum('iujv,jkuw->ikvw', V['caca'], T2['ccaa'])
        C2["ccaa"] += scale * -1.000 * einsum('iujv,jkuw->kiwv', V['caca'], T2['ccaa'])
        C2["ccaa"] += scale * -1.000 * einsum('iujv,jkwu->kivw', V['caca'], T2['ccaa'])
        C2["ccaa"] += scale * -1.000 * einsum('iujv,jkwu->ikwv', V['caca'], T2['ccaa'])
        C2["ccaa"] += scale * +0.500 * einsum('iujv,jkwx,wu->ikvx', V['caca'], T2['ccaa'], g1)
        C2["ccaa"] += scale * +0.500 * einsum('iujv,jkwx,wu->kixv', V['caca'], T2['ccaa'], g1)
        C2["ccaa"] += scale * +0.500 * einsum('iujv,jkwx,xu->kivw', V['caca'], T2['ccaa'], g1)
        C2["ccaa"] += scale * +0.500 * einsum('iujv,jkwx,xu->ikwv', V['caca'], T2['ccaa'], g1)
        C2["ccaa"] += scale * -1.000 * einsum('iuja,kiva->jkuv', V['cacv'], T2['ccav'])
        C2["ccaa"] += scale * -1.000 * einsum('iuja,kiva->kjvu', V['cacv'], T2['ccav'])
        C2["ccaa"] += scale * -1.000 * einsum('iuja,ikva->kjuv', V['cacv'], T2['ccav'])
        C2["ccaa"] += scale * -1.000 * einsum('iuja,ikva->jkvu', V['cacv'], T2['ccav'])
        C2["ccaa"] += scale * +1.000 * einsum('iuvj,jkuw->ikvw', V['caac'], S2['ccaa'])
        C2["ccaa"] += scale * +1.000 * einsum('iuvj,jkuw->kiwv', V['caac'], S2['ccaa'])
        C2["ccaa"] += scale * -0.500 * einsum('iuvj,jkwx,wu->ikvx', V['caac'], S2['ccaa'], g1)
        C2["ccaa"] += scale * -0.500 * einsum('iuvj,jkwx,wu->kixv', V['caac'], S2['ccaa'], g1)
        C2["ccaa"] += scale * +1.000 * einsum('iuaj,kiva->jkuv', V['cavc'], S2['ccav'])
        C2["ccaa"] += scale * +1.000 * einsum('iuaj,kiva->kjvu', V['cavc'], S2['ccav'])
        C2["ccaa"] += scale * +0.500 * einsum('iauv,jwxa,vw->ijux', V['cvaa'], S2['caav'], g1)
        C2["ccaa"] += scale * +0.500 * einsum('iauv,jwxa,vw->jixu', V['cvaa'], S2['caav'], g1)
        C2["ccaa"] += scale * -0.500 * einsum('iauv,jwxa,uw->ijvx', V['cvaa'], T2['caav'], g1)
        C2["ccaa"] += scale * -0.500 * einsum('iauv,jwxa,uw->jixv', V['cvaa'], T2['caav'], g1)
        C2["ccaa"] += scale * -0.500 * einsum('iauv,jwax,uw->jivx', V['cvaa'], T2['cava'], g1)
        C2["ccaa"] += scale * -0.500 * einsum('iauv,jwax,uw->ijxv', V['cvaa'], T2['cava'], g1)
        C2["ccaa"] += scale * +1.000 * einsum('uvwx,ijuv->ijwx', V['aaaa'], T2['ccaa'])
        C2["ccaa"] += scale * -0.500 * einsum('uvwx,ijyv,yu->ijwx', V['aaaa'], T2['ccaa'], g1)
        C2["ccaa"] += scale * -0.500 * einsum('uvwx,ijyv,yu->jixw', V['aaaa'], T2['ccaa'], g1)
        C2["ccav"] += scale * +1.000 * einsum('ijkl,klua->ijua', V['cccc'], T2['ccav'])
        C2["ccav"] += scale * +1.000 * einsum('ijku,kuva->ijva', V['ccca'], T2['caav'])
        C2["ccav"] += scale * -0.500 * einsum('ijku,kvwa,uv->ijwa', V['ccca'], T2['caav'], e1)
        C2["ccav"] += scale * +1.000 * einsum('ijku,kuav->jiva', V['ccca'], T2['cava'])
        C2["ccav"] += scale * -0.500 * einsum('ijku,kvaw,uv->jiwa', V['ccca'], T2['cava'], e1)
        C2["ccav"] += scale * -1.000 * einsum('iujv,jkua->ikva', V['caca'], T2['ccav'])
        C2["ccav"] += scale * -1.000 * einsum('iujv,kjua->kiva', V['caca'], T2['ccav'])
        C2["ccav"] += scale * +0.500 * einsum('iujv,jkwa,wu->ikva', V['caca'], T2['ccav'], g1)
        C2["ccav"] += scale * +0.500 * einsum('iujv,kjwa,wu->kiva', V['caca'], T2['ccav'], g1)
        C2["ccav"] += scale * -1.000 * einsum('iuja,jkuv->kiva', V['cacv'], T2['ccaa'])
        C2["ccav"] += scale * -1.000 * einsum('iuja,jkvu->ikva', V['cacv'], T2['ccaa'])
        C2["ccav"] += scale * +0.500 * einsum('iuja,jkvw,vu->kiwa', V['cacv'], T2['ccaa'], g1)
        C2["ccav"] += scale * +0.500 * einsum('iuja,jkvw,wu->ikva', V['cacv'], T2['ccaa'], g1)
        C2["ccav"] += scale * -1.000 * einsum('iuja,ikab->jkub', V['cacv'], T2['ccvv'])
        C2["ccav"] += scale * -1.000 * einsum('iuja,ikba->kjub', V['cacv'], T2['ccvv'])
        C2["ccav"] += scale * +1.000 * einsum('iuvj,jkua->ikva', V['caac'], S2['ccav'])
        C2["ccav"] += scale * -0.500 * einsum('iuvj,jkwa,wu->ikva', V['caac'], S2['ccav'], g1)
        C2["ccav"] += scale * +1.000 * einsum('iuaj,jkuv->kiva', V['cavc'], S2['ccaa'])
        C2["ccav"] += scale * -0.500 * einsum('iuaj,jkvw,vu->kiwa', V['cavc'], S2['ccaa'], g1)
        C2["ccav"] += scale * +1.000 * einsum('iuaj,ikab->jkub', V['cavc'], S2['ccvv'])
        C2["ccav"] += scale * -1.000 * einsum('iajb,kjua->kiub', V['cvcv'], T2['ccav'])
        C2["ccav"] += scale * -1.000 * einsum('iajb,jkua->ikub', V['cvcv'], T2['ccav'])
        C2["ccav"] += scale * +0.500 * einsum('iauv,jwba,vw->ijub', V['cvaa'], S2['cavv'], g1)
        C2["ccav"] += scale * -0.500 * einsum('iauv,jwba,uw->ijvb', V['cvaa'], T2['cavv'], g1)
        C2["ccav"] += scale * -0.500 * einsum('iauv,jwab,uw->jivb', V['cvaa'], T2['cavv'], g1)
        C2["ccav"] += scale * -0.500 * einsum('iaub,jvwa,uv->jiwb', V['cvav'], T2['caav'], g1)
        C2["ccav"] += scale * -0.500 * einsum('iaub,jvaw,uv->ijwb', V['cvav'], T2['cava'], g1)
        C2["ccav"] += scale * +1.000 * einsum('iabj,kjua->kiub', V['cvvc'], S2['ccav'])
        C2["ccav"] += scale * +0.500 * einsum('iabu,jvwa,uv->jiwb', V['cvva'], S2['caav'], g1)
        C2["ccav"] += scale * +1.000 * einsum('uavb,ijua->ijvb', V['avav'], T2['ccav'])
        C2["ccav"] += scale * -0.500 * einsum('uavb,ijwa,wu->ijvb', V['avav'], T2['ccav'], g1)
        C2["ccav"] += scale * +1.000 * einsum('uabv,ijua->jivb', V['avva'], T2['ccav'])
        C2["ccav"] += scale * -0.500 * einsum('uabv,ijwa,wu->jivb', V['avva'], T2['ccav'], g1)
        C2["ccvv"] += scale * +1.000 * einsum('ijkl,klab->ijab', V['cccc'], T2['ccvv'])
        C2["ccvv"] += scale * +1.000 * einsum('ijku,kuab->jiba', V['ccca'], T2['cavv'])
        C2["ccvv"] += scale * +1.000 * einsum('ijku,kuab->ijab', V['ccca'], T2['cavv'])
        C2["ccvv"] += scale * -0.500 * einsum('ijku,kvab,uv->jiba', V['ccca'], T2['cavv'], e1)
        C2["ccvv"] += scale * -0.500 * einsum('ijku,kvab,uv->ijab', V['ccca'], T2['cavv'], e1)
        C2["ccvv"] += scale * -1.000 * einsum('iuja,jkub->ikab', V['cacv'], T2['ccav'])
        C2["ccvv"] += scale * -1.000 * einsum('iuja,jkub->kiba', V['cacv'], T2['ccav'])
        C2["ccvv"] += scale * -1.000 * einsum('iuja,kjub->kiab', V['cacv'], T2['ccav'])
        C2["ccvv"] += scale * -1.000 * einsum('iuja,kjub->ikba', V['cacv'], T2['ccav'])
        C2["ccvv"] += scale * +0.500 * einsum('iuja,jkvb,vu->ikab', V['cacv'], T2['ccav'], g1)
        C2["ccvv"] += scale * +0.500 * einsum('iuja,jkvb,vu->kiba', V['cacv'], T2['ccav'], g1)
        C2["ccvv"] += scale * +0.500 * einsum('iuja,kjvb,vu->kiab', V['cacv'], T2['ccav'], g1)
        C2["ccvv"] += scale * +0.500 * einsum('iuja,kjvb,vu->ikba', V['cacv'], T2['ccav'], g1)
        C2["ccvv"] += scale * +1.000 * einsum('iuaj,jkub->ikab', V['cavc'], S2['ccav'])
        C2["ccvv"] += scale * +1.000 * einsum('iuaj,jkub->kiba', V['cavc'], S2['ccav'])
        C2["ccvv"] += scale * -0.500 * einsum('iuaj,jkvb,vu->ikab', V['cavc'], S2['ccav'], g1)
        C2["ccvv"] += scale * -0.500 * einsum('iuaj,jkvb,vu->kiba', V['cavc'], S2['ccav'], g1)
        C2["ccvv"] += scale * -1.000 * einsum('iajb,jkac->ikbc', V['cvcv'], T2['ccvv'])
        C2["ccvv"] += scale * -1.000 * einsum('iajb,jkac->kicb', V['cvcv'], T2['ccvv'])
        C2["ccvv"] += scale * -1.000 * einsum('iajb,jkca->kibc', V['cvcv'], T2['ccvv'])
        C2["ccvv"] += scale * -1.000 * einsum('iajb,jkca->ikcb', V['cvcv'], T2['ccvv'])
        C2["ccvv"] += scale * -0.500 * einsum('iaub,jvca,uv->ijbc', V['cvav'], T2['cavv'], g1)
        C2["ccvv"] += scale * -0.500 * einsum('iaub,jvca,uv->jicb', V['cvav'], T2['cavv'], g1)
        C2["ccvv"] += scale * -0.500 * einsum('iaub,jvac,uv->jibc', V['cvav'], T2['cavv'], g1)
        C2["ccvv"] += scale * -0.500 * einsum('iaub,jvac,uv->ijcb', V['cvav'], T2['cavv'], g1)
        C2["ccvv"] += scale * +1.000 * einsum('iabj,jkac->ikbc', V['cvvc'], S2['ccvv'])
        C2["ccvv"] += scale * +1.000 * einsum('iabj,jkac->kicb', V['cvvc'], S2['ccvv'])
        C2["ccvv"] += scale * +0.500 * einsum('iabu,jvca,uv->ijbc', V['cvva'], S2['cavv'], g1)
        C2["ccvv"] += scale * +0.500 * einsum('iabu,jvca,uv->jicb', V['cvva'], S2['cavv'], g1)
        C2["caaa"] += scale * +1.000 * einsum('ijku,ijvw->kuvw', V['ccca'], T2['ccaa'])
        C2["caaa"] += scale * +1.000 * einsum('iujv,jvwx->iuwx', V['caca'], T2['caaa'])
        C2["caaa"] += scale * -1.000 * einsum('iujv,jwux->iwvx', V['caca'], T2['caaa'])
        C2["caaa"] += scale * -1.000 * einsum('iujv,jwxu->iwxv', V['caca'], T2['caaa'])
        C2["caaa"] += scale * -0.500 * einsum('iujv,jwxy,vw->iuxy', V['caca'], T2['caaa'], e1)
        C2["caaa"] += scale * +0.500 * einsum('iujv,jwxy,xu->iwvy', V['caca'], T2['caaa'], g1)
        C2["caaa"] += scale * +0.500 * einsum('iujv,jwxy,yu->iwxv', V['caca'], T2['caaa'], g1)
        C2["caaa"] += scale * -1.000 * einsum('iuja,ivwa->jvwu', V['cacv'], T2['caav'])
        C2["caaa"] += scale * -1.000 * einsum('iuja,ivaw->jvuw', V['cacv'], T2['cava'])
        C2["caaa"] += scale * +1.000 * einsum('iuvj,jwux->iwvx', V['caac'], S2['caaa'])
        C2["caaa"] += scale * -0.500 * einsum('iuvj,jwxy,xu->iwvy', V['caac'], S2['caaa'], g1)
        C2["caaa"] += scale * +1.000 * einsum('iuvj,jvwx->iuxw', V['caac'], T2['caaa'])
        C2["caaa"] += scale * -0.500 * einsum('iuvj,jwxy,vw->iuyx', V['caac'], T2['caaa'], e1)
        C2["caaa"] += scale * +1.000 * einsum('iuaj,ivaw->jvuw', V['cavc'], S2['cava'])
        C2["caaa"] += scale * +0.500 * einsum('iauv,wxya,vx->iwuy', V['cvaa'], S2['aaav'], g1)
        C2["caaa"] += scale * -0.500 * einsum('iauv,wxya,ux->iwvy', V['cvaa'], T2['aaav'], g1)
        C2["caaa"] += scale * -0.500 * einsum('iauv,wxya,uw->ixyv', V['cvaa'], T2['aaav'], g1)
        C2["caaa"] += scale * +0.500 * einsum('uvwx,iyzu,wy->ivzx', V['aaaa'], S2['caaa'], g1)
        C2["caaa"] += scale * -0.500 * einsum('uvwx,iwyz,zu->ivyx', V['aaaa'], S2['caaa'], g1)
        C2["caaa"] += scale * +1.000 * einsum('uvwx,iyuv->iywx', V['aaaa'], T2['caaa'])
        C2["caaa"] += scale * -0.500 * einsum('uvwx,iyvz,zu->iyxw', V['aaaa'], T2['caaa'], g1)
        C2["caaa"] += scale * -0.500 * einsum('uvwx,iyzv,zu->iywx', V['aaaa'], T2['caaa'], g1)
        C2["caaa"] += scale * -0.500 * einsum('uvwx,iyzu,xy->ivzw', V['aaaa'], T2['caaa'], g1)
        C2["caaa"] += scale * +0.500 * einsum('uvwx,ixyz,zu->ivyw', V['aaaa'], T2['caaa'], g1)
        C2["caaa"] += scale * -0.500 * einsum('uvwx,iyuz,xy->ivwz', V['aaaa'], T2['caaa'], g1)
        C2["caaa"] += scale * +0.500 * einsum('uvwx,ixyz,yu->ivwz', V['aaaa'], T2['caaa'], g1)
        C2["caav"] += scale * +1.000 * einsum('ijku,ijva->kuva', V['ccca'], T2['ccav'])
        C2["caav"] += scale * +1.000 * einsum('iujv,jvwa->iuwa', V['caca'], T2['caav'])
        C2["caav"] += scale * -1.000 * einsum('iujv,jwua->iwva', V['caca'], T2['caav'])
        C2["caav"] += scale * -0.500 * einsum('iujv,jwxa,vw->iuxa', V['caca'], T2['caav'], e1)
        C2["caav"] += scale * +0.500 * einsum('iujv,jwxa,xu->iwva', V['caca'], T2['caav'], g1)
        C2["caav"] += scale * -1.000 * einsum('iuja,jvwu->ivwa', V['cacv'], T2['caaa'])
        C2["caav"] += scale * +0.500 * einsum('iuja,jvwx,xu->ivwa', V['cacv'], T2['caaa'], g1)
        C2["caav"] += scale * -1.000 * einsum('iuja,ivab->jvub', V['cacv'], T2['cavv'])
        C2["caav"] += scale * +1.000 * einsum('iuvj,jwua->iwva', V['caac'], S2['caav'])
        C2["caav"] += scale * -0.500 * einsum('iuvj,jwxa,xu->iwva', V['caac'], S2['caav'], g1)
        C2["caav"] += scale * +1.000 * einsum('iuvj,jvaw->iuwa', V['caac'], T2['cava'])
        C2["caav"] += scale * -0.500 * einsum('iuvj,jwax,vw->iuxa', V['caac'], T2['cava'], e1)
        C2["caav"] += scale * +1.000 * einsum('iuaj,ivab->jvub', V['cavc'], S2['cavv'])
        C2["caav"] += scale * -1.000 * einsum('iajb,juva->iuvb', V['cvcv'], T2['caav'])
        C2["caav"] += scale * +1.000 * einsum('iauv,ijuw->jvwa', V['cvaa'], S2['ccaa'])
        C2["caav"] += scale * -0.500 * einsum('iauv,ijwx,wu->jvxa', V['cvaa'], S2['ccaa'], g1)
        C2["caav"] += scale * +0.500 * einsum('iauv,wxab,vw->ixub', V['cvaa'], S2['aavv'], g1)
        C2["caav"] += scale * -1.000 * einsum('iauv,ijvw->juwa', V['cvaa'], T2['ccaa'])
        C2["caav"] += scale * +0.500 * einsum('iauv,ijwx,wv->juxa', V['cvaa'], T2['ccaa'], g1)
        C2["caav"] += scale * -0.500 * einsum('iauv,wxab,uw->ixvb', V['cvaa'], T2['aavv'], g1)
        C2["caav"] += scale * -1.000 * einsum('iaub,jivb->juva', V['cvav'], T2['ccav'])
        C2["caav"] += scale * -0.500 * einsum('iaub,vwxa,uv->iwxb', V['cvav'], T2['aaav'], g1)
        C2["caav"] += scale * +1.000 * einsum('iabu,jivb->juva', V['cvva'], S2['ccav'])
        C2["caav"] += scale * -0.500 * einsum('uvwx,iyua,xy->ivwa', V['aaaa'], T2['caav'], g1)
        C2["caav"] += scale * +0.500 * einsum('uvwx,ixya,yu->ivwa', V['aaaa'], T2['caav'], g1)
        C2["caav"] += scale * +1.000 * einsum('uavb,iwua->iwvb', V['avav'], T2['caav'])
        C2["caav"] += scale * -0.500 * einsum('uavb,iwxa,xu->iwvb', V['avav'], T2['caav'], g1)
        C2["caav"] += scale * -0.500 * einsum('uavb,iwxa,vw->iuxb', V['avav'], T2['caav'], g1)
        C2["caav"] += scale * +0.500 * einsum('uabv,iwxa,vw->iuxb', V['avva'], S2['caav'], g1)
        C2["caav"] += scale * +1.000 * einsum('uabv,iwau->iwvb', V['avva'], T2['cava'])
        C2["caav"] += scale * -0.500 * einsum('uabv,iwax,xu->iwvb', V['avva'], T2['cava'], g1)
        C2["cava"] += scale * +1.000 * einsum('ijku,jiva->kuav', V['ccca'], T2['ccav'])
        C2["cava"] += scale * +1.000 * einsum('iujv,jvaw->iuaw', V['caca'], T2['cava'])
        C2["cava"] += scale * -1.000 * einsum('iujv,jwau->iwav', V['caca'], T2['cava'])
        C2["cava"] += scale * -0.500 * einsum('iujv,jwax,vw->iuax', V['caca'], T2['cava'], e1)
        C2["cava"] += scale * +0.500 * einsum('iujv,jwax,xu->iwav', V['caca'], T2['cava'], g1)
        C2["cava"] += scale * -1.000 * einsum('iuja,jvuw->ivaw', V['cacv'], T2['caaa'])
        C2["cava"] += scale * +0.500 * einsum('iuja,jvwx,wu->ivax', V['cacv'], T2['caaa'], g1)
        C2["cava"] += scale * -1.000 * einsum('iuja,ivba->jvbu', V['cacv'], T2['cavv'])
        C2["cava"] += scale * +1.000 * einsum('iuvj,jvwa->iuaw', V['caac'], T2['caav'])
        C2["cava"] += scale * -0.500 * einsum('iuvj,jwxa,vw->iuax', V['caac'], T2['caav'], e1)
        C2["cava"] += scale * +1.000 * einsum('iuaj,jvuw->ivaw', V['cavc'], S2['caaa'])
        C2["cava"] += scale * -0.500 * einsum('iuaj,jvwx,wu->ivax', V['cavc'], S2['caaa'], g1)
        C2["cava"] += scale * -1.000 * einsum('iajb,juav->iubv', V['cvcv'], T2['cava'])
        C2["cava"] += scale * -1.000 * einsum('iauv,ijwv->juaw', V['cvaa'], T2['ccaa'])
        C2["cava"] += scale * +0.500 * einsum('iauv,ijwx,xv->juaw', V['cvaa'], T2['ccaa'], g1)
        C2["cava"] += scale * -0.500 * einsum('iauv,wxba,uw->ixbv', V['cvaa'], T2['aavv'], g1)
        C2["cava"] += scale * -1.000 * einsum('iaub,ijvb->juav', V['cvav'], T2['ccav'])
        C2["cava"] += scale * -0.500 * einsum('iaub,vwxa,uw->ivbx', V['cvav'], T2['aaav'], g1)
        C2["cava"] += scale * +1.000 * einsum('iabj,juav->iubv', V['cvvc'], S2['cava'])
        C2["cava"] += scale * +0.500 * einsum('iabu,vwxa,uw->ivbx', V['cvva'], S2['aaav'], g1)
        C2["cava"] += scale * +0.500 * einsum('uvwx,iyau,wy->ivax', V['aaaa'], S2['cava'], g1)
        C2["cava"] += scale * -0.500 * einsum('uvwx,iway,yu->ivax', V['aaaa'], S2['cava'], g1)
        C2["cava"] += scale * -0.500 * einsum('uvwx,iyau,xy->ivaw', V['aaaa'], T2['cava'], g1)
        C2["cava"] += scale * +0.500 * einsum('uvwx,ixay,yu->ivaw', V['aaaa'], T2['cava'], g1)
        C2["cava"] += scale * +1.000 * einsum('uavb,iwau->iwbv', V['avav'], T2['cava'])
        C2["cava"] += scale * -0.500 * einsum('uavb,iwax,xu->iwbv', V['avav'], T2['cava'], g1)
        C2["cava"] += scale * -0.500 * einsum('uavb,iwax,vw->iubx', V['avav'], T2['cava'], g1)
        C2["cava"] += scale * +1.000 * einsum('uabv,iwua->iwbv', V['avva'], T2['caav'])
        C2["cava"] += scale * -0.500 * einsum('uabv,iwxa,xu->iwbv', V['avva'], T2['caav'], g1)
        C2["cavv"] += scale * +1.000 * einsum('ijku,ijab->kuab', V['ccca'], T2['ccvv'])
        C2["cavv"] += scale * +1.000 * einsum('iujv,jvab->iuab', V['caca'], T2['cavv'])
        C2["cavv"] += scale * -0.500 * einsum('iujv,jwab,vw->iuab', V['caca'], T2['cavv'], e1)
        C2["cavv"] += scale * -1.000 * einsum('iuja,jvub->ivab', V['cacv'], T2['caav'])
        C2["cavv"] += scale * +0.500 * einsum('iuja,jvwb,wu->ivab', V['cacv'], T2['caav'], g1)
        C2["cavv"] += scale * -1.000 * einsum('iuja,jvbu->ivba', V['cacv'], T2['cava'])
        C2["cavv"] += scale * +0.500 * einsum('iuja,jvbw,wu->ivba', V['cacv'], T2['cava'], g1)
        C2["cavv"] += scale * +1.000 * einsum('iuvj,jvab->iuba', V['caac'], T2['cavv'])
        C2["cavv"] += scale * -0.500 * einsum('iuvj,jwab,vw->iuba', V['caac'], T2['cavv'], e1)
        C2["cavv"] += scale * +1.000 * einsum('iuaj,jvub->ivab', V['cavc'], S2['caav'])
        C2["cavv"] += scale * -0.500 * einsum('iuaj,jvwb,wu->ivab', V['cavc'], S2['caav'], g1)
        C2["cavv"] += scale * -1.000 * einsum('iajb,juac->iubc', V['cvcv'], T2['cavv'])
        C2["cavv"] += scale * -1.000 * einsum('iajb,juca->iucb', V['cvcv'], T2['cavv'])
        C2["cavv"] += scale * +1.000 * einsum('iauv,ijub->jvba', V['cvaa'], S2['ccav'])
        C2["cavv"] += scale * -0.500 * einsum('iauv,ijwb,wu->jvba', V['cvaa'], S2['ccav'], g1)
        C2["cavv"] += scale * -1.000 * einsum('iauv,ijvb->juba', V['cvaa'], T2['ccav'])
        C2["cavv"] += scale * -1.000 * einsum('iauv,jivb->juab', V['cvaa'], T2['ccav'])
        C2["cavv"] += scale * +0.500 * einsum('iauv,ijwb,wv->juba', V['cvaa'], T2['ccav'], g1)
        C2["cavv"] += scale * +0.500 * einsum('iauv,jiwb,wv->juab', V['cvaa'], T2['ccav'], g1)
        C2["cavv"] += scale * -1.000 * einsum('iaub,ijbc->juca', V['cvav'], T2['ccvv'])
        C2["cavv"] += scale * -1.000 * einsum('iaub,ijcb->juac', V['cvav'], T2['ccvv'])
        C2["cavv"] += scale * -0.500 * einsum('iaub,vwac,uv->iwbc', V['cvav'], T2['aavv'], g1)
        C2["cavv"] += scale * -0.500 * einsum('iaub,vwca,uv->iwcb', V['cvav'], T2['aavv'], g1)
        C2["cavv"] += scale * +1.000 * einsum('iabj,juac->iubc', V['cvvc'], S2['cavv'])
        C2["cavv"] += scale * +1.000 * einsum('iabu,ijbc->juca', V['cvva'], S2['ccvv'])
        C2["cavv"] += scale * +0.500 * einsum('iabu,vwac,uv->iwbc', V['cvva'], S2['aavv'], g1)
        C2["cavv"] += scale * -0.500 * einsum('uavb,iwca,vw->iucb', V['avav'], T2['cavv'], g1)
        C2["cavv"] += scale * -0.500 * einsum('uavb,iwac,vw->iubc', V['avav'], T2['cavv'], g1)
        C2["cavv"] += scale * +0.500 * einsum('uabv,iwca,vw->iucb', V['avva'], S2['cavv'], g1)
        C2["aaav"] += scale * +1.000 * einsum('iauv,iwux->wvxa', V['cvaa'], S2['caaa'])
        C2["aaav"] += scale * -0.500 * einsum('iauv,iwxy,xu->wvya', V['cvaa'], S2['caaa'], g1)
        C2["aaav"] += scale * -1.000 * einsum('iauv,iwvx->wuxa', V['cvaa'], T2['caaa'])
        C2["aaav"] += scale * -1.000 * einsum('iauv,iwxv->uwxa', V['cvaa'], T2['caaa'])
        C2["aaav"] += scale * +0.500 * einsum('iauv,iwxy,xv->wuya', V['cvaa'], T2['caaa'], g1)
        C2["aaav"] += scale * +0.500 * einsum('iauv,iwxy,yv->uwxa', V['cvaa'], T2['caaa'], g1)
        C2["aaav"] += scale * -1.000 * einsum('iaub,ivwb->uvwa', V['cvav'], T2['caav'])
        C2["aaav"] += scale * -1.000 * einsum('iaub,ivbw->vuwa', V['cvav'], T2['cava'])
        C2["aaav"] += scale * +1.000 * einsum('iabu,ivbw->vuwa', V['cvva'], S2['cava'])
        C2["aaav"] += scale * +0.500 * einsum('uvwx,yzua,wy->vzxa', V['aaaa'], S2['aaav'], g1)
        C2["aaav"] += scale * -0.500 * einsum('uvwx,wyza,zu->vyxa', V['aaaa'], S2['aaav'], g1)
        C2["aaav"] += scale * +1.000 * einsum('uvwx,wxya->uvya', V['aaaa'], T2['aaav'])
        C2["aaav"] += scale * -0.500 * einsum('uvwx,yxza,wy->uvza', V['aaaa'], T2['aaav'], e1)
        C2["aaav"] += scale * -0.500 * einsum('uvwx,xyza,wy->vuza', V['aaaa'], T2['aaav'], e1)
        C2["aaav"] += scale * -0.500 * einsum('uvwx,yzua,xy->vzwa', V['aaaa'], T2['aaav'], g1)
        C2["aaav"] += scale * +0.500 * einsum('uvwx,xyza,zu->vywa', V['aaaa'], T2['aaav'], g1)
        C2["aaav"] += scale * -0.500 * einsum('uvwx,yzua,xz->yvwa', V['aaaa'], T2['aaav'], g1)
        C2["aaav"] += scale * +0.500 * einsum('uvwx,yxza,zu->yvwa', V['aaaa'], T2['aaav'], g1)
        C2["aaav"] += scale * +1.000 * einsum('uavb,wxua->wxvb', V['avav'], T2['aaav'])
        C2["aaav"] += scale * -0.500 * einsum('uavb,wxya,yu->wxvb', V['avav'], T2['aaav'], g1)
        C2["aaav"] += scale * -0.500 * einsum('uavb,wxya,vx->wuyb', V['avav'], T2['aaav'], g1)
        C2["aaav"] += scale * -0.500 * einsum('uavb,wxya,vw->uxyb', V['avav'], T2['aaav'], g1)
        C2["aaav"] += scale * +0.500 * einsum('uabv,wxya,vx->wuyb', V['avva'], S2['aaav'], g1)
        C2["aaav"] += scale * +1.000 * einsum('uabv,wxua->xwvb', V['avva'], T2['aaav'])
        C2["aaav"] += scale * -0.500 * einsum('uabv,wxya,yu->xwvb', V['avva'], T2['aaav'], g1)
        C2["aavv"] += scale * +1.000 * einsum('iauv,iwub->vwab', V['cvaa'], S2['caav'])
        C2["aavv"] += scale * +1.000 * einsum('iauv,iwub->wvba', V['cvaa'], S2['caav'])
        C2["aavv"] += scale * -0.500 * einsum('iauv,iwxb,xu->vwab', V['cvaa'], S2['caav'], g1)
        C2["aavv"] += scale * -0.500 * einsum('iauv,iwxb,xu->wvba', V['cvaa'], S2['caav'], g1)
        C2["aavv"] += scale * -1.000 * einsum('iauv,iwvb->uwab', V['cvaa'], T2['caav'])
        C2["aavv"] += scale * -1.000 * einsum('iauv,iwvb->wuba', V['cvaa'], T2['caav'])
        C2["aavv"] += scale * +0.500 * einsum('iauv,iwxb,xv->uwab', V['cvaa'], T2['caav'], g1)
        C2["aavv"] += scale * +0.500 * einsum('iauv,iwxb,xv->wuba', V['cvaa'], T2['caav'], g1)
        C2["aavv"] += scale * -1.000 * einsum('iauv,iwbv->wuab', V['cvaa'], T2['cava'])
        C2["aavv"] += scale * -1.000 * einsum('iauv,iwbv->uwba', V['cvaa'], T2['cava'])
        C2["aavv"] += scale * +0.500 * einsum('iauv,iwbx,xv->wuab', V['cvaa'], T2['cava'], g1)
        C2["aavv"] += scale * +0.500 * einsum('iauv,iwbx,xv->uwba', V['cvaa'], T2['cava'], g1)
        C2["aavv"] += scale * -1.000 * einsum('iaub,ivbc->uvac', V['cvav'], T2['cavv'])
        C2["aavv"] += scale * -1.000 * einsum('iaub,ivbc->vuca', V['cvav'], T2['cavv'])
        C2["aavv"] += scale * -1.000 * einsum('iaub,ivcb->vuac', V['cvav'], T2['cavv'])
        C2["aavv"] += scale * -1.000 * einsum('iaub,ivcb->uvca', V['cvav'], T2['cavv'])
        C2["aavv"] += scale * +1.000 * einsum('iabu,ivbc->uvac', V['cvva'], S2['cavv'])
        C2["aavv"] += scale * +1.000 * einsum('iabu,ivbc->vuca', V['cvva'], S2['cavv'])
        C2["aavv"] += scale * +1.000 * einsum('uvwx,wxab->uvab', V['aaaa'], T2['aavv'])
        C2["aavv"] += scale * -0.500 * einsum('uvwx,yxab,wy->uvab', V['aaaa'], T2['aavv'], e1)
        C2["aavv"] += scale * -0.500 * einsum('uvwx,yxab,wy->vuba', V['aaaa'], T2['aavv'], e1)
        C2["aavv"] += scale * -0.500 * einsum('uavb,wxac,vw->uxbc', V['avav'], T2['aavv'], g1)
        C2["aavv"] += scale * -0.500 * einsum('uavb,wxac,vw->xucb', V['avav'], T2['aavv'], g1)
        C2["aavv"] += scale * -0.500 * einsum('uavb,wxca,vw->xubc', V['avav'], T2['aavv'], g1)
        C2["aavv"] += scale * -0.500 * einsum('uavb,wxca,vw->uxcb', V['avav'], T2['aavv'], g1)
        C2["aavv"] += scale * +0.500 * einsum('uabv,wxac,vw->uxbc', V['avva'], S2['aavv'], g1)
        C2["aavv"] += scale * +0.500 * einsum('uabv,wxac,vw->xucb', V['avva'], S2['aavv'], g1)


    def _aux_chunks(self, naux):
        """Auxiliary-index ranges sized so that a chunk of B['vv'] holds _chunk elements."""
        step = max(1, min(naux, self._chunk // max(self.nvirt**2, 1)))
        return [slice(q, min(q + step, naux)) for q in range(0, naux, step)]

    def H2_T2_C1_non_od_large(self, C1, B, S2, cumulants, scale=1.0):
        # V['cvvv'][i,a,b,c] = B['cv'][Q,i,b] B['vv'][Q,a,c], and likewise for
        # V['avvv'] with B['av']. Folding the amplitudes into the first factor
        # leaves an intermediate the size of a three-index block.
        g1 = cumulants['gamma1']
        Bg = einsum('Qub,uv->Qvb', B['av'], g1)

        # C1["av"] += scale * +1.000 * einsum('iabc,iubc->ua', V['cvvv'], S2['cavv'])
        # C1["av"] += scale * +0.500 * einsum('uabc,vwcb,uw->va', V['avvv'], S2['aavv'], g1)
        W = einsum('Qib,iubc->Quc', B['cv'], S2['cavv'])
        W += 0.5 * einsum('Qwb,uwcb->Quc', Bg, S2['aavv'])
        C1["av"] += scale * einsum('Qac,Quc->ua', B['vv'], W)

        # C1["cv"] += scale * +1.000 * einsum('iabc,jicb->ja', V['cvvv'], S2['ccvv'])
        # C1["cv"] += scale * +0.500 * einsum('uabc,ivcb,uv->ia', V['avvv'], S2['cavv'], g1)
        W = einsum('Qib,jicb->Qjc', B['cv'], S2['ccvv'])
        W += 0.5 * einsum('Qvb,jvcb->Qjc', Bg, S2['cavv'])
        C1["cv"] += scale * einsum('Qac,Qjc->ja', B['vv'], W)

    def H2_T1_C2_non_od_large(self, C2, B, T1, cumulants, scale=1.0):
        # sum_a V[xabc] T1[ya] = sum_Q B[Q,x,b] X[Q,y,c], X = B['vv'] . T1
        Xa = einsum('Qac,ua->Quc', B['vv'], T1['av'])
        Xc = einsum('Qac,ia->Qic', B['vv'], T1['cv'])

        # C2["aavv"] += scale * +1.000 * einsum('uabc,va->uvbc', V['avvv'], T1['av'])
        # C2["aavv"] += scale * +1.000 * einsum('uabc,va->vucb', V['avvv'], T1['av'])
        R = einsum('Qub,Qvc->uvbc', B['av'], Xa)
        R += R.transpose(1, 0, 3, 2)
        C2["aavv"] += scale * R

        # C2["cavv"] += scale * +1.000 * einsum('iabc,ua->iubc', V['cvvv'], T1['av'])
        # C2["cavv"] += scale * +1.000 * einsum('uabc,ia->iucb', V['avvv'], T1['cv'])
        C2["cavv"] += scale * einsum('Qib,Quc->iubc', B['cv'], Xa)
        C2["cavv"] += scale * einsum('Qub,Qic->iucb', B['av'], Xc)

        # C2["ccvv"] += scale * +1.000 * einsum('iabc,ja->ijbc', V['cvvv'], T1['cv'])
        # C2["ccvv"] += scale * +1.000 * einsum('iabc,ja->jicb', V['cvvv'], T1['cv'])
        R = einsum('Qib,Qjc->ijbc', B['cv'], Xc)
        R += R.transpose(1, 0, 3, 2)
        C2["ccvv"] += scale * R

    def H2_T2_C2_non_od_large(self, C2, B, T2, cumulants, scale=1.0, ccvv_ladder=True):
        # Every term here contracts one hole pair of the amplitudes with
        #     sum_Q B[Q,x,c] (T_pair . B[Q])[.., d],
        # so it runs pair by pair as two GEMMs over a chunk of the auxiliary
        # index, straight out of the stored three-index blocks: the virtual-
        # cubed and virtual-quartic integrals are never formed. Blocks missing
        # from C2 are skipped: those with core holes, or those without. So is the
        # ladder of the ccvv amplitudes if not ccvv_ladder.
        with_core, without_core = "ccvv" in C2, "aavv" in C2
        g1 = cumulants['gamma1']
        nc, na, nv = self.ncore, self.nact, self.nvirt
        Bvv, Bav = B['vv'], B['av']

        # amplitudes with one virtual index, with the -1/2 g1 term folded into
        # the active index that meets V['avvv']
        U_ccav = T2['ccav'] - 0.5 * einsum('ijxa,xu->ijua', T2['ccav'], g1)
        U_caav = T2['caav'] - 0.5 * einsum('ivwa,wu->ivua', T2['caav'], g1)
        U_cava = T2['cava'] - 0.5 * einsum('ivaw,wu->ivau', T2['cava'], g1)
        U_aaav = T2['aaav'] - 0.5 * einsum('vwxa,xu->vwua', T2['aaav'], g1)
        R_ccvv = np.zeros((nc, nc, nv, nv))
        R_aavv = np.zeros((na, na, nv, nv))

        for q in self._aux_chunks(Bvv.shape[0]):
            nq = q.stop - q.start
            # The chunk laid out as [b, Q, d] and [u, Q, b], so that each
            # product below is one GEMM over a compound (index, Q) dimension.
            # B['vv'] is symmetric in its virtual indices, so as stored it is
            # also the [(Q, c), a] factor.
            Bvv_t = np.ascontiguousarray(Bvv[q].transpose(1, 0, 2))
            Bav_t = np.ascontiguousarray(Bav[q].transpose(1, 0, 2))
            Bvv_m = Bvv_t.reshape(nv, nq * nv)
            Bvv_l = Bvv_t.reshape(nv * nq, nv)
            Bav_l = Bav_t.reshape(na * nq, nv)
            Bvv_r = Bvv[q].reshape(nq * nv, nv)

            def ladder(T):
                """sum_ab V[abcd] T[ab] = sum_Q (B[Q]^T T B[Q])[cd]"""
                W = T @ Bvv_m
                return Bvv_l.T @ W.reshape(nv * nq, nv)

            # The two products below have an active index on one side, too few
            # rows to keep a GEMM busy on their own, so each takes the pairs
            # sharing a first hole index as one stack.
            def avvv_one(U):
                """sum_ua V[uabc] U[n,u,a] = sum_Q (B['av'][Q]^T U[n] B['vv'][Q])[bc]"""
                n = U.shape[0]
                Z = U.reshape(n * na, nv) @ Bvv_m
                return np.matmul(Bav_l.T, Z.reshape(n, na * nq, nv))

            def avvv_two(T):
                """sum_bc V[uabc] T[n,b,c] = sum_Q (B['av'][Q] T[n] B['vv'][Q])[ua]"""
                n = T.shape[0]
                Z = Bav_l @ T.transpose(1, 0, 2).reshape(nv, n * nv)
                Z = np.ascontiguousarray(Z.reshape(na, nq, n, nv).transpose(2, 0, 1, 3))
                return (Z.reshape(n * na, nq * nv) @ Bvv_r).reshape(n, na, nv)

            # C2["ccvv"] += scale * +1.000 * einsum('abcd,ijab->ijcd', V['vvvv'], T2['ccvv'])
            # T2[ij] = T2[ji]^T, so the ladder of the ji pair is the transpose
            for i in range(nc if with_core and ccvv_ladder else 0):
                for j in range(i, nc):
                    R = ladder(T2['ccvv'][i, j])
                    C2["ccvv"][i, j] += scale * R
                    if j != i:
                        C2["ccvv"][j, i] += scale * R.T

            # C2["aavv"] += scale * +1.000 * einsum('abcd,uvab->uvcd', V['vvvv'], T2['aavv'])
            for u in range(na if without_core else 0):
                for v in range(u, na):
                    R = ladder(T2['aavv'][u, v])
                    C2["aavv"][u, v] += scale * R
                    if v != u:
                        C2["aavv"][v, u] += scale * R.T

            # C2["cavv"] += scale * +1.000 * einsum('abcd,iuab->iucd', V['vvvv'], T2['cavv'])
            for i in range(nc if with_core else 0):
                for v in range(na):
                    C2["cavv"][i, v] += scale * ladder(T2['cavv'][i, v])

            # C2["cavv"] += scale * +1.000 * einsum('uabc,ivua->ivbc', V['avvv'], U_caav)
            # C2["cavv"] += scale * +1.000 * einsum('uabc,ivau->ivcb', V['avvv'], U_cava)
            # C2["caav"] += scale * +1.000 * einsum('uabc,ivbc->ivua', V['avvv'], T2['cavv'])
            # C2["cava"] += scale * +1.000 * einsum('uabc,ivcb->ivau', V['avvv'], T2['cavv'])
            for i in range(nc if with_core else 0):
                T = T2['cavv'][i]
                R = avvv_one(U_caav[i])
                R += avvv_one(U_cava[i].transpose(0, 2, 1)).transpose(0, 2, 1)
                C2["cavv"][i] += scale * R
                C2["caav"][i] += scale * avvv_two(T)
                C2["cava"][i] += scale * avvv_two(T.transpose(0, 2, 1)).transpose(0, 2, 1)

            # C2["ccav"] += scale * +1.000 * einsum('uabc,ijbc->ijua', V['avvv'], T2['ccvv'])
            # C2["ccvv"] += scale * +1.000 * einsum('uabc,ijua->ijbc', V['avvv'], U_ccav)
            # C2["ccvv"] += scale * +1.000 * einsum('uabc,ijua->jicb', V['avvv'], U_ccav)
            for i in range(nc if with_core else 0):
                C2["ccav"][i] += scale * avvv_two(T2['ccvv'][i])
                R_ccvv[i] += avvv_one(U_ccav[i])

            # C2["aaav"] += scale * +1.000 * einsum('uabc,vwbc->vwua', V['avvv'], T2['aavv'])
            # C2["aavv"] += scale * +1.000 * einsum('uabc,vwua->vwbc', V['avvv'], U_aaav)
            # C2["aavv"] += scale * +1.000 * einsum('uabc,vwua->wvcb', V['avvv'], U_aaav)
            for u in range(na if without_core else 0):
                C2["aaav"][u] += scale * avvv_two(T2['aavv'][u])
                R_aavv[u] += avvv_one(U_aaav[u])

        if with_core:
            R_ccvv += R_ccvv.transpose(1, 0, 3, 2)
            C2["ccvv"] += scale * R_ccvv
        if without_core:
            R_aavv += R_aavv.transpose(1, 0, 3, 2)
            C2["aavv"] += scale * R_aavv
    # fmt: on
