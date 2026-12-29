"""Diodes, bipolar transistors, MOSFETs, JFETs and controlled switches: the standard SPICE equations at 27 C.

A device is described by its control voltages ``u`` (such as Vbe and Vbc) and
by functions of ``u`` that give the current into, and the charge on, each of
its nodes. ``control`` is the matrix that turns node voltages into ``u``.

Slopes come from complex-step differentiation: evaluating a formula at
``u + jh`` gives its exact derivative as the imaginary part over ``h``. So the
formulas are written once, with no hand-made derivatives to get wrong. The
one rule is to branch on real parts, never on complex values.
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass

import numpy as np

from .errors import SimulationError
from .mna import GROUND, System
from .models import Model

VT = 1.38064852e-23 * 300.15 / 1.6021766208e-19  # kT/q at 27 C
GMIN = 1e-12  # across every junction, as in SPICE
EPS0 = 8.854187817e-12
_STEP = 1e-30


def _exp(x):
    """exp that continues as a straight line above e^80, so a bad guess cannot overflow."""
    return cmath.exp(x) if x.real < 80 else math.exp(80) * (1 + x - 80)


def _junction_current(v, i_sat: float, nvt: float):
    if v.real >= -3 * nvt:
        return i_sat * (_exp(v / nvt) - 1)
    return -i_sat * (1 + (3 * nvt / (v * math.e)) ** 3)


def _junction_charge(v, c0: float, vj: float, m: float, fc: float):
    if c0 == 0:
        return 0.0
    if v.real < fc * vj:
        return c0 * vj * (1 - (1 - v / vj) ** (1 - m)) / (1 - m)
    f1 = vj * (1 - (1 - fc) ** (1 - m)) / (1 - m)
    f2, f3 = (1 - fc) ** (1 + m), 1 - fc * (1 + m)
    return c0 * (f1 + (f3 * (v - fc * vj) + m / (2 * vj) * (v * v - (fc * vj) ** 2)) / f2)


def _critical(i_sat: float, nvt: float) -> float:
    return nvt * math.log(nvt / (math.sqrt(2) * i_sat))


def _limit_junction(new: float, old: float, nvt: float, critical: float) -> float:
    """SPICE's pnjlim: move along the diode's logarithm instead of its exponential."""
    if new <= critical or abs(new - old) <= 2 * nvt:
        return new
    if old > 0:
        arg = 1 + (new - old) / nvt
        return old + nvt * math.log(arg) if arg > 0 else critical
    return nvt * math.log(new / nvt)


def _limit_step(new: float, old: float, most: float) -> float:
    return old + max(-most, min(most, new - old))


class Device:
    refdes: str
    nodes: list[int]
    control: np.ndarray  # rows: control voltages, columns: nodes

    def start(self) -> np.ndarray:
        raise NotImplementedError

    def currents(self, u) -> list:
        raise NotImplementedError

    def charges(self, u) -> list:
        raise NotImplementedError

    def limit(self, new: np.ndarray, old: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def bias(self, u: np.ndarray) -> dict[str, float]:
        """What to show in the operating-point table."""
        raise NotImplementedError

    def controls(self, x: np.ndarray) -> np.ndarray:
        return self.control @ np.array([0.0 if n == GROUND else x[n] for n in self.nodes])

    def _evaluate(self, fn, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``fn`` at ``u``, and its slope with respect to each control voltage."""
        plain = [complex(v) for v in u]
        table = []
        for k, v in enumerate(plain):
            probe = list(plain)
            probe[k] = complex(v.real, _STEP)
            table.append(fn(probe))
        slopes = [[y.imag / _STEP for y in row] for row in zip(*table, strict=True)]
        return np.array([y.real for y in table[0]], float), np.array(slopes)

    def linearized(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Node currents at ``u``, and their slopes with respect to the control voltages."""
        return self._evaluate(self.currents, u)

    def stored(self, u: np.ndarray, before=None) -> tuple[np.ndarray, np.ndarray]:
        """Node charges at ``u`` and their slopes. ``before`` is what :meth:`remember` gave for the last time point."""
        return self._evaluate(self.charges, u)

    def remember(self, u: np.ndarray, charges: np.ndarray):
        """What :meth:`stored` needs to know about the last time point, worked out once per step."""
        return None

    def capacitance(self, u: np.ndarray) -> np.ndarray:
        """Small-signal capacitance between nodes."""
        return self.stored(u)[1] @ self.control


def _inside(s: System, refdes: str, outer: int, ohms: float, name: str) -> int:
    """The node behind a series resistance, or the outer node when there is none."""
    if ohms <= 0:
        return outer
    inner = s.internal(f"{refdes} {name}")
    s.add_conductance(outer, inner, 1 / ohms)
    return inner


class Diode(Device):
    def __init__(self, refdes: str, model: Model, s: System, anode: int, cathode: int):
        g = model.get
        self.refdes = refdes
        self.i_sat, self.nvt = g("IS", 1e-14), g("N", 1.0) * VT
        self.isr, self.nr_vt, self.ikf = g("ISR"), g("NR", 2.0) * VT, g("IKF")
        self.cj, self.vj, self.m, self.fc = g("CJO"), g("VJ", 1.0), min(g("M", 0.5), 0.9), g("FC", 0.5)
        self.tt = g("TT")
        self.nbv_vt = g("NBV", g("N", 1.0)) * VT
        self.bv = self._breakdown(g("BV"), g("IBV", 1e-3)) if g("BV") else None
        self.nodes = [_inside(s, refdes, anode, g("RS"), "junction"), cathode]
        self.control = np.array([[1.0, -1.0]])
        self.critical = _critical(self.i_sat, self.nvt)

    def _breakdown(self, bv: float, ibv: float) -> float:
        """Shift BV so the exponential passes through (BV, IBV), as SPICE does."""
        bv = abs(bv)
        if ibv < self.i_sat * bv / VT:
            return bv
        x = bv - self.nbv_vt * math.log(1 + ibv / self.i_sat)
        for _ in range(25):
            x = bv - self.nbv_vt * math.log(ibv / self.i_sat + 1 - x / VT)
        return x

    def start(self):
        return np.array([self.critical])

    def _forward(self, v):
        if self.bv is not None and v.real < -self.bv:
            return -self.i_sat * _exp(-(self.bv + v) / self.nbv_vt)
        i = _junction_current(v, self.i_sat, self.nvt)
        if self.isr:
            i += _junction_current(v, self.isr, self.nr_vt) * ((1 - v / self.vj) ** 2 + 0.005) ** (self.m / 2)
        if self.ikf > 0 and i.real > 0:
            i = i / (1 + cmath.sqrt(i / self.ikf))
        return i

    def currents(self, u):
        i = self._forward(u[0]) + GMIN * u[0]
        return [i, -i]

    def charges(self, u):
        q = self.tt * self._forward(u[0]) + _junction_charge(u[0], self.cj, self.vj, self.m, self.fc)
        return [q, -q]

    def limit(self, new, old):
        v, was = new[0], old[0]
        if self.bv is not None and v < min(0.0, -self.bv + 10 * self.nvt):
            critical = _critical(self.i_sat, self.nbv_vt)
            return np.array([-(_limit_junction(-(v + self.bv), -(was + self.bv), self.nbv_vt, critical) + self.bv)])
        return np.array([_limit_junction(v, was, self.nvt, self.critical)])

    def bias(self, u):
        return {"I": self.currents([complex(u[0])])[0].real, "V": u[0]}


class Bipolar(Device):
    """Gummel-Poon. ``u`` = Vbe, Vbc, V(base terminal to collector), V(across the base resistance), V(substrate)."""

    def __init__(self, refdes: str, model: Model, s: System, c: int, b: int, e: int, substrate: int = GROUND):
        g = model.get
        self.refdes, self.sign = refdes, 1.0 if model.kind == "NPN" else -1.0
        self.i_sat, self.bf, self.br = g("IS", 1e-16), g("BF", 100.0), g("BR", 1.0)
        self.nf_vt, self.nr_vt = g("NF", 1.0) * VT, g("NR", 1.0) * VT
        self.ise, self.ne_vt, self.isc, self.nc_vt = g("ISE"), g("NE", 1.5) * VT, g("ISC"), g("NC", 2.0) * VT
        self.g_af, self.g_ar, self.g_kf, self.g_kr = (1 / g(k) if g(k) else 0.0 for k in ("VAF", "VAR", "IKF", "IKR"))
        self.rb, self.irb = g("RB"), g("IRB")
        self.rbm = g("RBM") or self.rb
        self.cje, self.vje, self.mje = g("CJE"), g("VJE", 0.75), g("MJE", 0.33)
        self.cjc, self.vjc, self.mjc, self.xcjc = g("CJC"), g("VJC", 0.75), g("MJC", 0.33), g("XCJC", 1.0)
        self.cjs, self.vjs, self.mjs, self.fc = g("CJS"), g("VJS", 0.75), g("MJS"), g("FC", 0.5)
        self.tf, self.xtf, self.vtf, self.itf, self.tr = g("TF"), g("XTF"), g("VTF"), g("ITF"), g("TR")
        c1 = _inside(s, refdes, c, g("RC"), "collector")
        e1 = _inside(s, refdes, e, g("RE"), "emitter")
        b1 = s.internal(f"{refdes} base") if self.rb > 0 else b
        self.nodes = [c1, b1, e1, b, substrate]
        self.control = self.sign * np.array([[0, 1, -1, 0, 0], [-1, 1, 0, 0, 0], [-1, 0, 0, 1, 0], [0, -1, 0, 1, 0],
                                             [-1, 0, 0, 0, 1.0]])
        self.critical = _critical(self.i_sat, VT)

    def start(self):
        return np.array([self.critical, 0.0, 0.0, 0.0, 0.0])

    def _transport(self, vbe, vbc):
        """Forward and reverse junction currents, and the normalized base charge."""
        ibe = _junction_current(vbe, self.i_sat, self.nf_vt) + GMIN * vbe
        ibc = _junction_current(vbc, self.i_sat, self.nr_vt) + GMIN * vbc
        q1 = 1 / (1 - vbc * self.g_af - vbe * self.g_ar)
        arg = 1 + 4 * (self.g_kf * ibe + self.g_kr * ibc)
        qb = q1 * (1 + (cmath.sqrt(arg) if arg.real > 0 else 0.0)) / 2
        return ibe, ibc, qb

    def _terminal(self, vbe, vbc):
        ibe, ibc, qb = self._transport(vbe, vbc)
        leak_c = _junction_current(vbc, self.isc, self.nc_vt) if self.isc else 0.0
        leak_e = _junction_current(vbe, self.ise, self.ne_vt) if self.ise else 0.0
        ic = (ibe - ibc) / qb - ibc / self.br - leak_c
        ib = ibe / self.bf + leak_e + ibc / self.br + leak_c
        return ic, ib, qb

    def _base_resistance(self, ib: float, qb: float) -> float:
        if not self.irb:
            return self.rbm + (self.rb - self.rbm) / qb
        a = max(ib / self.irb, 1e-9)
        z = (-1 + math.sqrt(1 + 14.59025 * a)) / 2.4317 / math.sqrt(a)
        return self.rbm + 3 * (self.rb - self.rbm) * (math.tan(z) - z) / z / math.tan(z) ** 2

    def currents(self, u):
        ic, ib, qb = self._terminal(u[0], u[1])
        # the resistance is taken as constant for small signals, as SPICE does
        i_rb = u[3] / self._base_resistance(ib.real, qb.real) if self.rb > 0 else 0.0
        return [self.sign * i for i in (ic, ib - i_rb, -(ic + ib), i_rb, 0.0)]

    def charges(self, u):
        vbe, vbc, vbx, _vrb, vsub = u
        ibe, ibc, qb = self._transport(vbe, vbc)
        if self.tf and vbe.real > 0:
            extra = self.xtf
            if self.xtf and self.vtf:
                extra = extra * _exp(vbc / (1.44 * self.vtf))
            if self.xtf and self.itf:
                extra = extra * (ibe / (ibe + self.itf)) ** 2
            ibe = ibe * (1 + extra) / qb
        qe = self.tf * ibe + _junction_charge(vbe, self.cje, self.vje, self.mje, self.fc)
        qc = self.tr * ibc + _junction_charge(vbc, self.cjc * self.xcjc, self.vjc, self.mjc, self.fc)
        qx = _junction_charge(vbx, self.cjc * (1 - self.xcjc), self.vjc, self.mjc, self.fc)
        qs = _junction_charge(vsub, self.cjs, self.vjs, self.mjs, 0.0)
        return [self.sign * q for q in (-qc - qx - qs, qe + qc, -qe, qx, qs)]

    def limit(self, new, old):
        out = np.array(new)
        out[0] = _limit_junction(new[0], old[0], self.nf_vt, self.critical)
        out[1] = _limit_junction(new[1], old[1], self.nr_vt, self.critical)
        return out

    def bias(self, u):
        ic, ib, _qb = self._terminal(complex(u[0]), complex(u[1]))
        return {"IC": self.sign * ic.real, "IB": self.sign * ib.real,
                "VBE": self.sign * u[0], "VCE": self.sign * (u[0] - u[1])}


@dataclass
class Geometry:
    """A MOSFET's size, in meters and square meters. These are the SPICE defaults; schemcap's symbols give no size."""

    width: float = 1e-4
    length: float = 1e-4
    drain_area: float = 0.0
    source_area: float = 0.0
    drain_edge: float = 0.0
    source_edge: float = 0.0
    drain_squares: float = 1.0
    source_squares: float = 1.0


class Mosfet(Device):
    """SPICE level 1 with Meyer gate capacitances. ``u`` = Vgs, Vds, Vbs. The body is the source terminal by default."""

    def __init__(self, refdes: str, model: Model, s: System, d: int, g_node: int, source: int, body: int | None = None,
                 size: Geometry | None = None):
        g = model.get
        self.refdes, self.sign = refdes, 1.0 if model.kind == "NMOS" else -1.0
        size, count = size or Geometry(), g("COUNT", 1.0)
        width, length_eff = size.width * count, size.length - 2 * g("LD")
        if width <= 0 or length_eff <= 0:
            raise SimulationError(f"{refdes}: the channel's width and length must be greater than zero.")
        oxide = 3.9 * EPS0 / g("TOX") if g("TOX") else 0.0  # per area
        kp = g("KP", g("UO", 600.0) * 1e-4 * oxide if oxide else 2e-5)
        phi, gamma = g("PHI", 0.6), g("GAMMA")
        if g("NSUB") and oxide:
            doping = g("NSUB") * 1e6
            phi = g("PHI", max(0.1, 2 * VT * math.log(doping / 1.45e16)))
            gamma = g("GAMMA", math.sqrt(2 * 11.7 * EPS0 * 1.6021766208e-19 * doping) / oxide)
        self.beta, self.lam, self.phi, self.gamma = kp * width / length_eff, g("LAMBDA"), phi, gamma
        self.vbi = self.sign * g("VTO") - gamma * math.sqrt(phi)
        self.pb, self.fc = g("PB", 0.8), g("FC", 0.5)
        areas = [a * count for a in (size.drain_area, size.source_area)]
        edges = [e * count for e in (size.drain_edge, size.source_edge)]
        by_area = g("JS") > 0 and min(areas) > 0
        self.i_drain, self.i_source = [g("JS") * a for a in areas] if by_area else [g("IS", 1e-14)] * 2
        self.cbd, self.cbs = (g(key) or g("CJ") * a for key, a in zip(("CBD", "CBS"), areas, strict=True))
        self.edge_d, self.edge_s = (g("CJSW") * e for e in edges)
        self.mj, self.mjsw = min(g("MJ", 0.5), 0.9), min(g("MJSW", 0.5), 0.9)
        self.c_ox = oxide * width * length_eff
        self.cgs, self.cgd, self.cgb = g("CGSO") * width, g("CGDO") * width, g("CGBO") * length_eff * count
        r_drain, r_source = g("RD") or g("RSH") * size.drain_squares, g("RS") or g("RSH") * size.source_squares
        self.nodes = [_inside(s, refdes, d, r_drain, "drain"), g_node,
                      _inside(s, refdes, source, r_source, "source"), source if body is None else body]
        self.control = self.sign * np.array([[0, 1, -1, 0], [1, 0, -1, 0], [0, 0, -1, 1.0]])
        self.critical = _critical(self.i_source, VT)

    def _threshold(self, vbs):
        root = math.sqrt(self.phi)
        if vbs.real <= 0:
            bend = cmath.sqrt(self.phi - vbs)
        else:
            bend = root - vbs / (2 * root)
            bend = bend if bend.real > 0 else 0.0
        return self.vbi + self.gamma * bend

    def start(self):
        return np.array([self._threshold(0.0).real, 0.0, 0.0])

    def _channel(self, vgs, vds, vbs):
        if vds.real < 0:  # drain and source trade places
            return -self._channel(vgs - vds, -vds, vbs - vds)
        over = vgs - self._threshold(vbs)
        if over.real <= 0:
            return 0.0 * vds
        beta = self.beta * (1 + self.lam * vds)
        return beta * over**2 / 2 if over.real <= vds.real else beta * vds * (over - vds / 2)

    def _bulk(self, v, i_sat):
        return i_sat * (_exp(v / VT) - 1) + GMIN * v

    def currents(self, u):
        vgs, vds, vbs = u
        i_d, i_bs, i_bd = self._channel(vgs, vds, vbs), self._bulk(vbs, self.i_source), self._bulk(vbs - vds, self.i_drain)
        return [self.sign * i for i in (i_d - i_bd, 0.0, -i_d - i_bs, i_bs + i_bd)]

    def charges(self, u):
        """The two body junctions; the gate is in :meth:`capacitance`."""
        q_bs, q_bd = (_junction_charge(v, area, self.pb, self.mj, self.fc) + _junction_charge(v, edge, self.pb, self.mjsw, self.fc)
                      for v, area, edge in ((u[2], self.cbs, self.edge_s), (u[2] - u[1], self.cbd, self.edge_d)))
        return [self.sign * q for q in (-q_bd, 0.0, -q_bs, q_bs + q_bd)]

    def gate_capacitances(self, u) -> tuple[float, float, float]:
        """Meyer's Cgs, Cgd and Cgb, with the overlaps."""
        vgs, vds, vbs = u
        if vds < 0:
            cgd, cgs, cgb = self._meyer(vgs - vds, -vds, vbs - vds)
        else:
            cgs, cgd, cgb = self._meyer(vgs, vds, vbs)
        return cgs + self.cgs, cgd + self.cgd, cgb + self.cgb

    def _meyer(self, vgs, vds, vbs):
        over = vgs - self._threshold(vbs).real
        c, phi = self.c_ox, self.phi
        cgs = cgd = cgb = 0.0
        if over <= -phi:
            cgb = c
        elif over <= 0:
            cgb = -over * c / phi
        if over > 0:
            cgs = 2 * c / 3
        elif over > -phi / 2:
            cgs = 2 * (over * c / (1.5 * phi) + c / 3)
        sat = max(over, 0.025)
        if over > -phi / 2 and vds < sat:
            span = (2 * sat - vds) ** 2
            cgd = cgs * (1 - sat**2 / span)
            cgs = cgs * (1 - (sat - vds) ** 2 / span)
        return cgs, cgd, cgb

    def stored(self, u, before=None):
        """Adds the gate, whose capacitances are not the slopes of any charge.

        So, as in SPICE, the gate charge is the last one plus the mean
        capacitance times the change in voltage.
        """
        if self.cbd or self.cbs or self.edge_d or self.edge_s:
            charge, slope = super().stored(u)
        else:
            charge, slope = np.zeros(4), np.zeros((4, 3))
        caps = self.gate_capacitances(u.tolist())
        if before is not None:
            u0, caps0, gate0 = before
            caps = [(a + b) / 2 for a, b in zip(caps, caps0, strict=True)]
            gate = self._gate(caps)
            return charge + gate0 + gate @ (u - u0), slope + gate
        return charge, slope + self._gate(caps)

    def remember(self, u, charges):
        body = np.array([q.real for q in self.charges([complex(v) for v in u])])
        return u, self.gate_capacitances(u.tolist()), charges - body

    def _gate(self, caps) -> np.ndarray:
        """Slopes of the node charges with respect to Vgs, Vds and Vbs."""
        cgs, cgd, cgb = (self.sign * c for c in caps)
        return np.array([[-cgd, cgd, 0.0], [cgs + cgd + cgb, -cgd, -cgb], [-cgs, 0.0, 0.0], [-cgb, 0.0, cgb]])

    def limit(self, new, old):
        return np.array([_limit_step(new[0], old[0], 1 + abs(old[0] - self._threshold(0.0).real)),
                         _limit_step(new[1], old[1], 4 + 2 * abs(old[1])),
                         _limit_junction(new[2], old[2], VT, self.critical)])

    def bias(self, u):
        i_d = self.currents([complex(v) for v in u])[0]
        return {"ID": complex(i_d).real, "VGS": self.sign * u[0], "VDS": self.sign * u[1]}


class Jfet(Device):
    """Shichman-Hodges. ``u`` = Vgs, Vgd."""

    def __init__(self, refdes: str, model: Model, s: System, d: int, g_node: int, source: int):
        g = model.get
        self.refdes, self.sign = refdes, 1.0 if model.kind == "NJF" else -1.0
        self.vto, self.beta, self.lam = g("VTO", -2.0), g("BETA", 1e-4), g("LAMBDA")
        self.b = g("B", 1.0)
        self.i_sat, self.pb, self.fc = g("IS", 1e-14), g("PB", 1.0), g("FC", 0.5)
        self.cgs, self.cgd = g("CGS"), g("CGD")
        self.nodes = [_inside(s, refdes, d, g("RD"), "drain"), g_node, _inside(s, refdes, source, g("RS"), "source")]
        self.control = self.sign * np.array([[0, 1, -1], [-1, 1, 0.0]])
        self.critical = _critical(self.i_sat, VT)

    def start(self):
        return np.array([-1.0, -1.0])

    def _channel(self, vgs, vds):
        if vds.real < 0:
            return -self._channel(vgs - vds, -vds)
        over = vgs - self.vto
        if over.real <= 0:
            return 0.0 * vds
        beta, tail = self.beta * (1 + self.lam * vds), (1 - self.b) / (self.pb - self.vto)
        if over.real <= vds.real:
            return beta * over**2 * (self.b + tail * over)
        return beta * vds * (vds * (tail * vds - self.b) + over * (2 * self.b + 3 * tail * (over - vds)))

    def currents(self, u):
        vgs, vgd = u
        i_gs = _junction_current(vgs, self.i_sat, VT) + GMIN * vgs
        i_gd = _junction_current(vgd, self.i_sat, VT) + GMIN * vgd
        i_d = self._channel(vgs, vgs - vgd)
        return [self.sign * i for i in (i_d - i_gd, i_gs + i_gd, -i_d - i_gs)]

    def charges(self, u):
        q_gs = _junction_charge(u[0], self.cgs, self.pb, 0.5, self.fc)
        q_gd = _junction_charge(u[1], self.cgd, self.pb, 0.5, self.fc)
        return [self.sign * q for q in (-q_gd, q_gs + q_gd, -q_gs)]

    def limit(self, new, old):
        out = [_limit_junction(n, o, VT, self.critical) for n, o in zip(new, old, strict=True)]
        return np.array([_limit_step(n, o, 2 + 2 * abs(o - self.vto)) for n, o in zip(out, old, strict=True)])

    def bias(self, u):
        i_d = self.currents([complex(v) for v in u])[0]
        return {"ID": complex(i_d).real, "VGS": self.sign * u[0], "VDS": self.sign * (u[0] - u[1])}


@dataclass
class SwitchLaw:
    """How a switch's resistance follows its control, in volts or amperes.

    With ``smooth`` it slides from ``off`` at ``open_at`` to ``on`` at ``closed_at``. Otherwise it jumps:
    it closes when the control goes past ``closed_at``, and opens when it falls below ``open_at``.
    """

    on: float
    off: float
    closed_at: float
    open_at: float
    smooth: bool = False

    @classmethod
    def from_model(cls, model: Model) -> SwitchLaw:
        g = model.get
        if model.kind in ("VSWITCH", "ISWITCH"):  # PSpice's
            closed_at = g("VON", 1.0 if model.kind == "VSWITCH" else 1e-3)
            return cls(g("RON", 1.0), g("ROFF", 1e6), closed_at, g("VOFF"), smooth=True)
        middle, half = g("VT"), g("VH")  # a negative VH asks for a smooth change, as in LTspice
        return cls(g("RON", 1.0), g("ROFF", 1e12), middle + abs(half), middle - abs(half), smooth=half < 0)


class Switch(Device):
    """A resistance R(control) between two nodes. ``u`` = the current through it, and the control.

    The current is an unknown of its own, whose equation is V(a) - V(b) - R I = 0; this device adds the last term.
    A switch that jumps keeps its state while a solution is worked out. The analysis then calls
    :meth:`wants_change`, and :meth:`flip` when the state does not fit the solution.
    """

    def __init__(self, refdes: str, law: SwitchLaw, s: System, a: int, b: int, control: tuple[int, ...], closed: bool):
        if law.on < 0 or law.off <= 0:
            raise SimulationError(f"{refdes}: the on resistance must not be negative, and the off resistance must be above zero.")
        if law.smooth and (law.on == 0 or law.closed_at == law.open_at):
            raise SimulationError(f"{refdes}: a switch that changes smoothly needs an on resistance above zero, and "
                                  "different levels for on and off.")
        self.refdes, self.law, self.closed = refdes, law, closed
        branch = s.branch(refdes)
        s.add_branch_kcl(branch, a, b)
        self.nodes = [branch, *control]
        self.control = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, -1.0]])[:, :1 + len(control)]

    def start(self):
        return np.zeros(2)

    def _resistance(self, control):
        law = self.law
        if not law.smooth:
            return law.on if self.closed else law.off
        span = law.closed_at - law.open_at
        x = (control - (law.closed_at + law.open_at) / 2) / span  # -1/2 is off, 1/2 is on
        if abs(x.real) >= 0.5:
            return law.on if x.real > 0 else law.off
        return cmath.exp((math.log(law.on) + math.log(law.off)) / 2 + math.log(law.on / law.off) * (1.5 * x - 2 * x**3))

    def currents(self, u):
        return [-self._resistance(u[1]) * u[0]] + [0.0] * (len(self.nodes) - 1)

    def charges(self, u):
        return [0.0 * u[0]] * len(self.nodes)

    def limit(self, new, old):
        return new

    def bias(self, u):
        return {}  # its current is a branch current

    def threshold(self) -> float:
        return self.law.open_at if self.closed else self.law.closed_at

    def wants_change(self, u: np.ndarray) -> bool:
        if self.law.smooth:
            return False
        return u[1] < self.law.open_at if self.closed else u[1] > self.law.closed_at

    def flip(self) -> None:
        self.closed = not self.closed
