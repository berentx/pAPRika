"""
Stage: host + guest parametrization.

Explicit ``host_mol2``/``host_frcmod`` and ``guest_mol2``/``guest_frcmod``
overrides always win. Otherwise the route comes from the config:

  Host (``host_ff`` / ``host_charge``):
    gaff2 + auto       β-CD (7 monomers, native) → bundled q4md (GAFF2 types +
                       q4md-CD RESP charges); other 6-8-monomer CDs →
                       CyclodextrinFragmenter AM1-BCC; else antechamber AM1-BCC
                       (the historical behaviour).
    gaff2 + am1bcc     AM1-BCC even for β-CD (fragmenter for CDs).
    gaff2 + frag_resp  GAFF2 types (fragmenter) + capped-monomer HF/6-31G*
                       RESP, per-conformer fits averaged (resp.py).
    gaff2 + joint_resp as frag_resp with one joint multi-conformer fit.
    q4md_cd            GLYCAM-typed q4md-CD files given as host_mol2/
                       host_frcmod; adds addAtomTypes + parm99.dat + the bundled
                       glycam04.dat to tleap (water/ions re-asserted after, see
                       common/leap.py).
  Guest (``guest_ff`` / ``guest_charge``):
    auto               resname CHL → bundled Lipid21, else GAFF2 + AM1-BCC.
    lipid21            bundled Lipid21 cholesterol.
    gaff2              am1bcc (default) or resp (joint multi-conformer).
    openff-2.2.1       OpenFF Sage 2.2.1 via Interchange (openff_param.py),
                       charges elf10 (NAGL, default) or resp.

Atom names never depend on the charge model: RESP/OpenFF guests and RESP
hosts keep the antechamber / fragmenter names of the AM1-BCC route.

After parametrization, atom names in complex.pdb are matched to the
parametrized mol2s via RDKit MCS (so that tleap can map types/charges
by atom name).
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path

from rdkit import Chem

from .atom_names import (
    load_molecule,
    match_atom_names,
    mol2_atom_names,
    mol2_net_charge,
)
from .openff_param import GLYCAM04_DAT

logger = logging.getLogger("param")

# Glucopyranose ring SMARTS used for BCD detection (matches α/β/γ-CD).
GLUCOPYRANOSE = "O1C(O)CCCC1"

# Force-field / charge choices (config keys host_ff, host_charge, guest_ff,
# guest_charge). "auto" reproduces the historical routes.
OPENFF_SAGE = "openff-2.2.1"
OPENFF_FORCEFIELDS = {
    "openff-2.2.1": "openff-2.2.1.offxml",
    "openff-2.3.0": "openff-2.3.0.offxml",
    "openff-3.0.0-rc1": "openff-3.0.0-rc1.offxml",
    "openff-3.0.0": "openff-3.0.0.offxml",
}
OPENFF_FFS = tuple(OPENFF_FORCEFIELDS)
HOST_FFS = ("gaff2", "q4md_cd", *OPENFF_FFS)
HOST_CHARGES = ("auto", "am1bcc", "nagl", "elf10", "frag_resp", "joint_resp")
HOST_FF_CHARGES = {
    "gaff2": ("auto", "am1bcc", "frag_resp", "joint_resp"),
    "q4md_cd": ("auto",),
    **{ff: ("auto", "nagl", "elf10", "frag_resp", "joint_resp") for ff in OPENFF_FFS},
}
GUEST_FFS = ("auto", "lipid21", "gaff2", *OPENFF_FFS)
GUEST_CHARGES = ("auto", "am1bcc", "resp", "elf10", "nagl")
# guest_ff → allowed guest_charge values (first non-auto one is the default)
GUEST_FF_CHARGES = {
    "auto": ("auto",),
    "lipid21": ("auto",),
    "gaff2": ("auto", "am1bcc", "resp"),
    **{ff: ("auto", "nagl", "elf10", "resp") for ff in OPENFF_FFS},
}

# q4md-CD (GLYCAM04-typed) host: atom types tleap must know before the host
# mol2 loads, then the Amber/GLYCAM parameter files the q4md frcmod builds on.
Q4MD_CD_ATOM_TYPES = (
    ("HO", "H", "sp3"),
    ("H1", "H", "sp3"),
    ("H2", "H", "sp3"),
    ("HC", "H", "sp3"),
    ("OH", "O", "sp3"),
    ("OS", "O", "sp3"),
    ("CG", "C", "sp3"),
)


def q4md_cd_leap_lines(glycam_dat: str | Path = GLYCAM04_DAT) -> list[str]:
    """tleap lines for a q4md-CD host. glycam04.dat redefines the TIP3P
    OW/HW parameters, so common/leap.py re-sources the water model after
    them (automatic whenever extra lines load parameters)."""
    types = " ".join(f'{{ "{t}" "{e}" "{h}" }}' for t, e, h in Q4MD_CD_ATOM_TYPES)
    return [
        f"addAtomTypes {{ {types} }}",
        "loadamberparams parm99.dat",
        f"loadamberparams {glycam_dat}",
    ]


# ── FF detection ─────────────────────────────────────────────────────────────


BUNDLED_Q4MD_MOL2 = (
    Path(__file__).resolve().parents[1]
    / "apr"
    / "data"
    / "q4md"
    / ("host.q4md_charges.mol2")
)


def _heavy_atom_count(mol) -> int:
    return sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() > 1)


def count_glucopyranose(mol) -> int:
    return len(mol.GetSubstructMatches(Chem.MolFromSmarts(GLUCOPYRANOSE)))


def detect_host_ff(host_path: Path) -> str:
    """
    Returns one of:
      'q4md'        — β-CD: exactly 7 glucopyranose monomers AND the same
                      heavy-atom count as the bundled q4md mol2 (so e.g. a
                      substituted 7-ring host is not given native β-CD
                      charges).
      'fragmenter'  — any other 6/7/8-monomer cyclodextrin; use
                      CyclodextrinFragmenter for per-fragment antechamber.
      'antechamber' — anything else; whole-molecule antechamber.

    mol2 inputs are read with elements derived from atom names when RDKit
    cannot parse their atom types (GAFF/Amber-typed mol2), so a GAFF-typed
    cyclodextrin is still recognised as one.
    """
    mol = load_molecule(Path(host_path))
    n = count_glucopyranose(mol)
    if n == 7:
        ref = load_molecule(BUNDLED_Q4MD_MOL2)
        n_heavy, n_ref = _heavy_atom_count(mol), _heavy_atom_count(ref)
        if n_heavy == n_ref:
            logger.info("detected β-cyclodextrin (7 monomers) → bundled q4md charges")
            return "q4md"
        logger.info(
            f"7-monomer host with {n_heavy} heavy atoms (bundled β-CD has "
            f"{n_ref}) → fragmenter"
        )
        return "fragmenter"
    if n in (6, 8):
        kind = "α" if n == 6 else "γ"
        logger.info(f"detected {kind}-cyclodextrin ({n} monomers) → fragmenter")
        return "fragmenter"
    return "antechamber"


def net_charge(path: Path) -> int:
    """Net charge of an input molecule: summed partial charges for mol2,
    RDKit formal charge otherwise."""
    path = Path(path)
    if path.suffix.lower() == ".mol2":
        return mol2_net_charge(path)
    return Chem.GetFormalCharge(load_molecule(path))


def detect_guest_ff(guest_resname: str) -> str:
    if guest_resname.upper() == "CHL":
        logger.info("guest resname=CHL → using bundled Lipid21 parameters")
        return "lipid21"
    return "antechamber"


# ── Route resolution ─────────────────────────────────────────────────────────


def _has_override(cfg, which: str) -> bool:
    return bool(getattr(cfg, f"{which}_mol2") and getattr(cfg, f"{which}_frcmod"))


def resolve_host_route(cfg, host_path: Path) -> tuple[str, str | None]:
    """(route, charge) for the host.

    route: 'override' | 'q4md' (bundled β-CD) | 'fragmenter' | 'antechamber'
    | 'openff'; charge: None (taken from the files) | 'q4md' | 'am1bcc' |
    'nagl' | 'elf10' | 'frag_resp' | 'joint_resp'."""
    if _has_override(cfg, "host"):
        return "override", None
    host_ff = getattr(cfg, "host_ff", "gaff2")
    if host_ff == "q4md_cd":
        raise ValueError(
            "host_ff: q4md_cd needs the GLYCAM-typed q4md-CD files as "
            "host_mol2 / host_frcmod"
        )
    charge = getattr(cfg, "host_charge", "auto")
    if host_ff in OPENFF_FORCEFIELDS:
        if charge in ("frag_resp", "joint_resp"):
            n = count_glucopyranose(load_molecule(Path(host_path)))
            if n not in (6, 7, 8):
                raise ValueError(
                    f"host_charge: {charge} needs a cyclodextrin host (6-8 "
                    f"glucopyranose monomers); {host_path} has {n}"
                )
        return "openff", ("nagl" if charge == "auto" else charge)
    if charge == "auto":
        route = detect_host_ff(host_path)
        return route, "q4md" if route == "q4md" else "am1bcc"
    n = count_glucopyranose(load_molecule(Path(host_path)))
    is_cd = n in (6, 7, 8)
    if charge in ("frag_resp", "joint_resp") and not is_cd:
        raise ValueError(
            f"host_charge: {charge} needs a cyclodextrin host (6-8 "
            f"glucopyranose monomers); {host_path} has {n}"
        )
    return ("fragmenter" if is_cd else "antechamber"), charge


def resolve_guest_route(cfg) -> tuple[str, str | None]:
    """(route, charge) for the guest. route: 'override' | 'lipid21' |
    'antechamber' (GAFF) | 'openff'; charge: None | 'am1bcc' | 'resp' |
    'elf10' | 'nagl'."""
    if _has_override(cfg, "guest"):
        return "override", None
    ff = getattr(cfg, "guest_ff", "auto")
    charge = getattr(cfg, "guest_charge", "auto")
    if ff == "auto":
        route = detect_guest_ff(cfg.guest_resname)
        return route, (None if route == "lipid21" else "am1bcc")
    if ff == "lipid21":
        return "lipid21", None
    if ff == "gaff2":
        return "antechamber", ("am1bcc" if charge == "auto" else charge)
    default_q = "elf10" if ff == OPENFF_SAGE else "nagl"
    return "openff", (default_q if charge == "auto" else charge)


def _check_openff_backend(forcefield: str) -> str | None:
    from . import openff_param

    fn = openff_param.openff_backend_error
    try:
        return fn(forcefield)
    except TypeError:
        return fn()


def param_backend_errors(cfg, P) -> list[str]:
    """Reasons the parametrization this config still needs cannot run here
    (missing QM / OpenFF backends). Params already on disk need nothing."""
    errs = []
    host_done = (P.host_par_dir / "host.mol2").exists() and (
        P.host_par_dir / "host.frcmod"
    ).exists()
    guest_done = (P.guest_par_dir / "guest.mol2").exists() and (
        P.guest_par_dir / "guest.frcmod"
    ).exists()
    host_ff = getattr(cfg, "host_ff", "gaff2")
    need_resp = (
        not host_done
        and not _has_override(cfg, "host")
        and getattr(cfg, "host_charge", "auto") in ("frag_resp", "joint_resp")
    )
    if (
        not host_done
        and not _has_override(cfg, "host")
        and host_ff in OPENFF_FORCEFIELDS
    ):
        reason = _check_openff_backend(OPENFF_FORCEFIELDS[host_ff])
        if reason:
            errs.append(f"host_ff: {host_ff}: {reason}")
    g_route, g_charge = resolve_guest_route(cfg)
    if not guest_done:
        need_resp = need_resp or g_charge == "resp"
        if g_route == "openff":
            reason = _check_openff_backend(OPENFF_FORCEFIELDS[cfg.guest_ff])
            if reason:
                errs.append(f"guest_ff: {cfg.guest_ff}: {reason}")
    if need_resp:
        from .resp import resp_backend_error

        reason = resp_backend_error(getattr(cfg, "resp_backend", "auto"))
        if reason:
            errs.append(f"RESP charges: {reason}")
    return errs


def route_leap_lines(cfg, P) -> list[str]:
    """tleap lines the configured FF routes need, before cfg.extra_leap_lines:
    q4md-CD atom types + parm99/glycam04, and any OpenFF host/guest
    addAtomTypes (leap_lines.json written by parametrization)."""
    lines = []
    host_ff = getattr(cfg, "host_ff", "gaff2")
    if host_ff == "q4md_cd":
        lines += q4md_cd_leap_lines()
    elif not _has_override(cfg, "host") and host_ff in OPENFF_FORCEFIELDS:
        f = P.host_par_dir / "leap_lines.json"
        if not f.exists():
            raise FileNotFoundError(
                f"{f} not found: the OpenFF host template has not been built "
                f"(run `init` or `param` first)"
            )
        lines += json.loads(f.read_text())
    if not _has_override(cfg, "guest") and resolve_guest_route(cfg)[0] == "openff":
        f = P.guest_par_dir / "leap_lines.json"
        if not f.exists():
            raise FileNotFoundError(
                f"{f} not found: the OpenFF guest template has not been built "
                f"(run `init` or `param` first)"
            )
        lines += json.loads(f.read_text())
    return lines


# ── Antechamber wrapper ──────────────────────────────────────────────────────


def _antechamber(
    input_path: Path,
    fmt: str,
    output_dir: Path,
    prefix: str,
    resname: str,
    gaff: str = "gaff2",
    pl: int = -1,
    charge_method: str = "bcc",
) -> tuple[Path, Path]:
    """Run antechamber + parmchk2; outputs <prefix>.mol2 and <prefix>.frcmod
    in `output_dir`. Returns (mol2, frcmod) paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_mol2 = output_dir / f"{prefix}.mol2"
    out_frcmod = output_dir / f"{prefix}.frcmod"

    if not out_mol2.exists():
        charge = net_charge(input_path)
        cmd = [
            "antechamber",
            "-fi",
            fmt,
            "-fo",
            "mol2",
            "-i",
            str(input_path.resolve()),
            "-o",
            out_mol2.name,
            "-c",
            charge_method,
            "-s",
            "2",
            "-at",
            gaff,
            "-rn",
            resname,
        ]
        if pl > 0:
            cmd += ["-pl", str(pl)]
        if charge != 0:
            cmd += ["-nc", str(charge)]
        logger.info(f"antechamber: {input_path} → {out_mol2}")
        subprocess.run(cmd, cwd=str(output_dir), check=True)

    if not out_frcmod.exists():
        cmd = [
            "parmchk2",
            "-i",
            out_mol2.name,
            "-f",
            "mol2",
            "-o",
            out_frcmod.name,
            "-s",
            gaff,
        ]
        subprocess.run(cmd, cwd=str(output_dir), check=True)

    return out_mol2, out_frcmod


def _formula(mol) -> dict:
    """Element counts (explicit and implicit H)."""
    out: dict = {}
    for a in mol.GetAtoms():
        out[a.GetSymbol()] = out.get(a.GetSymbol(), 0) + 1
        if a.GetTotalNumHs():
            out["H"] = out.get("H", 0) + a.GetTotalNumHs()
    return out


def _check_same_atoms(mol, mol2: Path) -> None:
    """The template mol2 must list `mol`'s atoms in the same order."""
    names = mol2_atom_names(mol2)
    if len(names) != mol.GetNumAtoms():
        raise RuntimeError(
            f"{mol2}: {len(names)} atoms, input molecule has {mol.GetNumAtoms()}"
        )
    ref = load_molecule(mol2)
    a = [x.GetAtomicNum() for x in mol.GetAtoms()]
    b = [x.GetAtomicNum() for x in ref.GetAtoms()]
    if a != b:
        raise RuntimeError(f"{mol2}: atom order differs from the input molecule")


def _resp_backend(cfg):
    from .resp import get_backend

    return get_backend(getattr(cfg, "resp_backend", "auto"))


# ── Parametrize host ─────────────────────────────────────────────────────────


def parametrize_host(cfg, P, host_path: Path, par_dir: Path) -> tuple[Path, Path]:
    """Returns (mol2, frcmod) for the host."""
    par_dir.mkdir(parents=True, exist_ok=True)
    out_mol2 = par_dir / "host.mol2"
    out_frcmod = par_dir / "host.frcmod"

    if out_mol2.exists() and out_frcmod.exists():
        logger.info(f"host params exist: {out_mol2}")
        return out_mol2, out_frcmod

    # Explicit overrides win over auto-detection.
    if _has_override(cfg, "host"):
        if getattr(cfg, "host_charge", "auto") != "auto":
            logger.warning(
                f"host_mol2/host_frcmod overrides given: host_charge "
                f"{cfg.host_charge} is ignored"
            )
        logger.info(f"host params: copying override {cfg.host_mol2}")
        shutil.copy(cfg.input_path(cfg.host_mol2), out_mol2)
        shutil.copy(cfg.input_path(cfg.host_frcmod), out_frcmod)
        return out_mol2, out_frcmod

    route, charge = resolve_host_route(cfg, host_path)
    resp = charge in ("frag_resp", "joint_resp")
    # RESP and OpenFF routes build a cheap GAFF2 template (Gasteiger charges)
    # first so host atom names stay identical to the AM1-BCC route.
    needs_tpl = resp or route == "openff"
    tpl_dir = par_dir / "template" if needs_tpl else par_dir
    tpl_mol2, tpl_frcmod = tpl_dir / "host.mol2", tpl_dir / "host.frcmod"
    name_route = route
    if route == "openff":
        n = count_glucopyranose(load_molecule(host_path))
        name_route = "fragmenter" if n in (6, 7, 8) else "antechamber"
    if name_route == "q4md":
        shutil.copy(P.data_dir / "q4md" / "host.q4md_charges.mol2", out_mol2)
        shutil.copy(P.data_dir / "q4md" / "host.frcmod", out_frcmod)
    elif name_route == "fragmenter":
        from paprika.build.system.fragmenter import CyclodextrinFragmenter

        tpl_dir.mkdir(parents=True, exist_ok=True)
        if not (tpl_mol2.exists() and tpl_frcmod.exists()):
            mol = load_molecule(host_path)
            frag = CyclodextrinFragmenter(mol)
            frag.parametrize(
                output_mol2=str(tpl_mol2),
                output_frcmod=str(tpl_frcmod),
                residue_name=cfg.host_resname,
                atom_type=cfg.gaff,
                charge_method="gas" if needs_tpl else "bcc",
                work_dir=str(tpl_dir),
            )
    else:
        _antechamber(
            host_path,
            host_path.suffix[1:],
            tpl_dir,
            prefix="host",
            resname=cfg.host_resname,
            gaff=cfg.gaff,
            pl=10,
            charge_method="gas" if needs_tpl else "bcc",
        )
    q = None
    if resp:
        from .resp import cyclodextrin_resp

        mol = load_molecule(host_path)
        _check_same_atoms(mol, tpl_mol2)
        q = cyclodextrin_resp(
            mol,
            par_dir / "resp",
            backend=_resp_backend(cfg),
            mode="joint" if charge == "joint_resp" else "ensemble",
            n_confs=int(getattr(cfg, "resp_conformers", 5)),
            gpus=list(cfg.cuda_gpus or []) or None,
        )
    if route == "openff":
        from .openff_param import openff_template

        mol = load_molecule(host_path)
        _check_same_atoms(mol, tpl_mol2)
        out = openff_template(
            mol,
            mol2_atom_names(tpl_mol2),
            cfg.host_resname,
            par_dir,
            charges=q,
            forcefield=OPENFF_FORCEFIELDS[cfg.host_ff],
            prefix="host",
        )
        if out["warnings"]:
            (par_dir / "openff_warnings.txt").write_text(
                "\n".join(out["warnings"]) + "\n"
            )
    elif resp:
        from .resp import splice_mol2_charges

        shutil.copy(tpl_frcmod, out_frcmod)
        splice_mol2_charges(tpl_mol2, out_mol2, q, Chem.GetFormalCharge(mol))
    logger.info(f"host params written ({route}, {charge}): {out_mol2}")
    return out_mol2, out_frcmod


# ── Parametrize guest ────────────────────────────────────────────────────────


def parametrize_guest(cfg, P, guest_path: Path, par_dir: Path) -> tuple[Path, Path]:
    par_dir.mkdir(parents=True, exist_ok=True)
    out_mol2 = par_dir / "guest.mol2"
    out_frcmod = par_dir / "guest.frcmod"

    if out_mol2.exists() and out_frcmod.exists():
        logger.info(f"guest params exist: {out_mol2}")
        return out_mol2, out_frcmod

    # Explicit overrides win over auto-detection.
    if _has_override(cfg, "guest"):
        if (getattr(cfg, "guest_ff", "auto"), getattr(cfg, "guest_charge", "auto")) != (
            "auto",
            "auto",
        ):
            logger.warning(
                "guest_mol2/guest_frcmod overrides given: guest_ff / "
                "guest_charge are ignored"
            )
        logger.info(f"guest params: copying override {cfg.guest_mol2}")
        shutil.copy(cfg.input_path(cfg.guest_mol2), out_mol2)
        shutil.copy(cfg.input_path(cfg.guest_frcmod), out_frcmod)
        return out_mol2, out_frcmod

    route, charge = resolve_guest_route(cfg)
    if route == "lipid21":
        bundled = P.data_dir / "lipid21" / "chl.lipid21.mol2"
        if _formula(load_molecule(guest_path)) != _formula(load_molecule(bundled)):
            msg = (
                f"{guest_path} is not cholesterol (formula differs from the "
                f"bundled Lipid21 {bundled.name})"
            )
            if getattr(cfg, "guest_ff", "auto") == "lipid21":
                raise ValueError(f"guest_ff: lipid21: {msg}")
            logger.warning(f"guest resname CHL → Lipid21, but {msg}")
        shutil.copy(bundled, out_mol2)
        shutil.copy(P.data_dir / "lipid21" / "chl.frcmod", out_frcmod)
    elif route == "antechamber" and charge == "am1bcc":
        _antechamber(
            guest_path,
            guest_path.suffix[1:],
            par_dir,
            prefix="guest",
            resname=cfg.guest_resname,
            gaff=cfg.gaff,
        )
    else:
        # GAFF2 template with Gasteiger charges: atom names (identical to the
        # AM1-BCC route), and for gaff2 + resp the types and frcmod.
        tpl_dir = par_dir / "template"
        tpl_mol2, tpl_frcmod = _antechamber(
            guest_path,
            guest_path.suffix[1:],
            tpl_dir,
            prefix="guest",
            resname=cfg.guest_resname,
            gaff=cfg.gaff,
            charge_method="gas",
        )
        mol = load_molecule(guest_path)
        _check_same_atoms(mol, tpl_mol2)
        q = None
        if charge == "resp":
            from .resp import molecule_resp

            q = molecule_resp(
                mol,
                par_dir / "resp",
                backend=_resp_backend(cfg),
                mode="joint",
                n_confs=int(getattr(cfg, "resp_conformers", 5)),
                gpus=list(cfg.cuda_gpus or []) or None,
            )
        if route == "antechamber":
            from .resp import splice_mol2_charges

            shutil.copy(tpl_frcmod, out_frcmod)
            splice_mol2_charges(tpl_mol2, out_mol2, q, Chem.GetFormalCharge(mol))
        else:
            from .openff_param import mol2_atom_types, openff_template, reserved_types

            # Avoid colliding with any custom atom types already allocated for
            # the host (e.g. when both host and guest use OpenFF).
            extra_reserved = None
            host_mol2 = P.host_par_dir / "host.mol2"
            if host_mol2.exists():
                extra_reserved = reserved_types() | mol2_atom_types(host_mol2)
            out = openff_template(
                mol,
                mol2_atom_names(tpl_mol2),
                cfg.guest_resname,
                par_dir,
                charges=q,
                forcefield=OPENFF_FORCEFIELDS[cfg.guest_ff],
                prefix="guest",
                reserved=extra_reserved,
            )
            if out["warnings"]:
                (par_dir / "openff_warnings.txt").write_text(
                    "\n".join(out["warnings"]) + "\n"
                )
    logger.info(f"guest params written ({route}, {charge}): {out_mol2}")
    return out_mol2, out_frcmod


# ── Parametrize co-solute (optional, e.g. pre-bound guest in 2:1 APR) ────────


def parametrize_cosolute(
    cfg, P, cosolute_path: Path, par_dir: Path
) -> tuple[Path, Path]:
    par_dir.mkdir(parents=True, exist_ok=True)
    out_mol2 = par_dir / "cosolute.mol2"
    out_frcmod = par_dir / "cosolute.frcmod"

    if out_mol2.exists() and out_frcmod.exists():
        logger.info(f"cosolute params exist: {out_mol2}")
        return out_mol2, out_frcmod

    if cfg.cosolute_mol2 and cfg.cosolute_frcmod:
        logger.info(f"cosolute params: copying override {cfg.cosolute_mol2}")
        shutil.copy(cfg.input_path(cfg.cosolute_mol2), out_mol2)
        shutil.copy(cfg.input_path(cfg.cosolute_frcmod), out_frcmod)
        return out_mol2, out_frcmod

    ff = detect_guest_ff(cfg.cosolute_resname)
    if ff == "lipid21":
        shutil.copy(P.data_dir / "lipid21" / "chl.lipid21.mol2", out_mol2)
        shutil.copy(P.data_dir / "lipid21" / "chl.frcmod", out_frcmod)
    else:
        _antechamber(
            cosolute_path,
            cosolute_path.suffix[1:],
            par_dir,
            prefix="cosolute",
            resname=cfg.cosolute_resname,
            gaff=cfg.gaff,
        )
    logger.info(f"cosolute params written: {out_mol2}")
    return out_mol2, out_frcmod


# ── Top-level orchestrator ───────────────────────────────────────────────────


def stage_param(cfg, P) -> dict:
    """
    Run shared host + guest (+ optional co-solute) parametrization (idempotent),
    then atom-name match the complex PDB. Returns {host_mol2, host_frcmod,
    guest_mol2, guest_frcmod, complex_matched[, cosolute_mol2, cosolute_frcmod]}.

    `cfg` supplies input file names, residue names, the GAFF flavour, the
    force-field / charge choices and the optional parameter overrides; `P`
    supplies the project directories (root, data_dir, host/guest/cosolute
    par dirs, complex_pdb).
    """
    host_path = cfg.input_path(cfg.host)
    guest_path = cfg.input_path(cfg.guest)
    if not host_path.exists():
        raise SystemExit(f"host file not found: {host_path}")
    if not guest_path.exists():
        raise SystemExit(f"guest file not found: {guest_path}")
    if not P.complex_pdb.exists():
        raise SystemExit(f"complex.pdb not found: {P.complex_pdb}")
    errs = param_backend_errors(cfg, P)
    if errs:
        raise SystemExit("cannot parametrize:\n  - " + "\n  - ".join(errs))

    host_mol2, host_frcmod = parametrize_host(cfg, P, host_path, P.host_par_dir)
    guest_mol2, guest_frcmod = parametrize_guest(cfg, P, guest_path, P.guest_par_dir)

    extra_templates = {}
    cosolute_out = {}
    if getattr(cfg, "cosolute", None) and getattr(cfg, "cosolute_resname", None):
        cosolute_path = cfg.input_path(cfg.cosolute)
        if not cosolute_path.exists():
            raise SystemExit(f"cosolute file not found: {cosolute_path}")
        cos_dir = getattr(P, "cosolute_par_dir", None) or (P.root / "cosolute")
        cos_mol2, cos_frcmod = parametrize_cosolute(cfg, P, cosolute_path, cos_dir)
        extra_templates[cfg.cosolute_resname] = cos_mol2
        cosolute_out = {"cosolute_mol2": cos_mol2, "cosolute_frcmod": cos_frcmod}

    matched = P.root / "complex_matched.pdb"
    if not matched.exists():
        match_atom_names(
            host_mol2,
            guest_mol2,
            P.complex_pdb,
            matched,
            host_resname=cfg.host_resname,
            guest_resname=cfg.guest_resname,
            extra_templates=extra_templates or None,
        )
    else:
        logger.info(f"using existing matched complex: {matched}")

    return {
        "host_mol2": host_mol2,
        "host_frcmod": host_frcmod,
        "guest_mol2": guest_mol2,
        "guest_frcmod": guest_frcmod,
        **cosolute_out,
        "complex_matched": matched,
    }
