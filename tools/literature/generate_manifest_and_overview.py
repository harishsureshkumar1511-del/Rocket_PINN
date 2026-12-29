import csv
import json
from pathlib import Path

ROOT_DIR = Path(r"E:\Rocket_PINN")
CACHE_PATH = ROOT_DIR / "metadata_cache.json"

# Exact verified Core_Focus and 2-sentence methodology/governing-equation takeaways per filename
CURATED_NOTES = {
    # --- 01_Rocket_Nozzle_Optimization ---
    "2017_Chaudhari_Analysis_of_Aerospike_Nozzle_Structural_Contour.pdf": (
        "Aerospike contour geometry & thrust-to-weight trade",
        "Evaluates parabolic, cubical, and semi-cubical parabolic aerospike nozzle contours formed by circular arcs and polynomial expansions to maximize thrust at minimum structural mass. Relates wall geometry modifications to nozzle thrust, structural stress, and effective vehicle gross lift-off weight."
    ),
    "2024_Silva_Aerospike_nozzle_contour_design_Angelino_s.pdf": (
        "Angelino method linear aerospike & RANS CFD",
        "Generates linear aerospike contours via Angelino's rapid expansion method for an exit Mach number of 4.16 and compares inviscid Euler against viscous realizable k-epsilon RANS simulations. Demonstrates altitude-compensating specific impulse behavior across overexpanded and underexpanded operating regimes."
    ),
    "2022_Sriganapathy_DESIGN_AND_ANALYSIS_AEROSPIKE_BELL_NOZZLE.pdf": (
        "Dimpled aerospike-bell hybrid RANS CFD",
        "Modifies an aerospike nozzle with an external bell section and surface dimples modeled in CATIA V5 and solved via ANSYS Fluent RANS CFD. Evaluates how dimple-induced boundary-layer turbulence delays flow separation to increase exit velocity, mass flow rate, and thrust."
    ),
    "1996_Follett_Optimization_Methodology_Unconventional_Rocket_Nozzle_D.pdf": (
        "3D unconventional nozzle CFD & optimization algorithms",
        "Couples CFD flowfield solvers and 3D streamline tracing with gradient-based, genetic, simplex, and response-surface optimization algorithms for non-axisymmetric bell-annular and X-33 linear aerospike nozzles. Compares convergence robustness and thrust maximization across rectangular and sector-shaped exit envelopes."
    ),
    "2023_Fernandes_A_shape_design_optimization_methodology_based.pdf": (
        "Free-form deformation + 2D MoC & SU2 Euler SBO",
        "Parameterizes rocket nozzle contours with free-form deformation (FFD) and maximizes thrust coefficient using a 2D Method of Characteristics (MoC) solver for rapid preliminary design. Cross-validates the optimal contours against surrogate-based optimization (SBO) coupled with high-fidelity SU2 compressible Euler simulations."
    ),
    "2019_Nemec_Adjoint_Based_Mesh_Adaptation_Shape_Optimization.pdf": (
        "Discrete adjoint Euler propulsion optimization",
        "Formulates adjoint-consistent permeable boundary conditions and mass-flow-rate functionals for the steady 3D compressible Euler equations to drive goal-oriented mesh adaptation and shape optimization. Examines shrouded supersonic nozzle trade-offs between maximizing propulsion performance and minimizing nearfield shock signatures."
    ),
    "1996_Follett_Application_of_Optimization_Techniques_Design_Unconvent.pdf": (
        "Genetic algorithm & Taguchi CFD nozzle optimization",
        "Integrates CFD analysis with genetic algorithms, Taguchi orthogonal arrays, and streamline tracing to optimize 2D and 3D unconventional thrusters with super-elliptic throats and rectangular/sector exits. Demonstrates multi-parameter thrust optimization across five rocket nozzle case studies including X-33 linear aerospike configurations."
    ),
    "1993_Iollo_Shape_optimization_governed_Euler_equations_adjoint.pdf": (
        "Continuous adjoint Euler equations with shocks",
        "Derives the continuous adjoint (costate) equations for optimal shape design of a quasi-1D Laval nozzle governed by the steady compressible Euler equations with embedded shocks. Resolves the analytical singularity in costate sensitivity across shock discontinuities to enable gradient-based contour optimization."
    ),
    "1997_Korte_Multidisciplinary_approach_linear_aerospike_nozzle_opti.pdf": (
        "Aerospike CFD-FEA multidisciplinary design optimization",
        "Couples nonlinear CFD thrust prediction with 3D finite-element structural weight and stress analysis under a multidisciplinary feasible (MDF) MDO architecture for linear aerospike nozzles. Demonstrates superior thrust-to-weight performance compared to sequential single-discipline aero-structural designs."
    ),
    "2018_Jger_Novell_Application_CFD_Rocket_Engine_Nozzle.pdf": (
        "Parametric CFD contour optimization for bell nozzles",
        "Constructs a coupled parametric CAD, structured mesh, and compressible CFD validation loop for converging-diverging conical and bell rocket nozzles at prescribed nozzle pressure ratios and lengths. Identifies contour parameters that minimize expansion losses and maximize deliverable thrust."
    ),
    "1996_Hussaini_Investigation_of_Low_Reynolds_Number_Rocket.pdf": (
        "Parabolized Navier-Stokes viscous nozzle optimization",
        "Solves the parabolized Navier-Stokes (PNS) equations inside a direct CFD optimization loop to design low-Reynolds-number conical and contoured nozzles without relying on post-hoc inviscid Rao boundary-layer corrections. Achieves higher thrust coefficients by capturing thick laminar boundary-layer viscous effects during shape optimization."
    ),
    "2025_Paredes_Design_Optimization_Early_Natural_Transition_Over.pdf": (
        "Adjoint CFD + linear stability boundary-layer design",
        "Combines discrete adjoint RANS/compressible CFD shape optimization with linear stability N-factor transition prediction for high-speed supersonic and hypersonic axisymmetric configurations. Modifies wall contours to control Mack first- and second-mode boundary-layer transition while preserving attached flow."
    ),
    "1983_Tuttle_Perfect_bell_nozzle_parametric_optimization_curves.pdf": (
        "Method of Characteristics bell nozzle thrust curves",
        "Computes axisymmetric Method of Characteristics (MoC) inviscid contours with wall-friction drag corrections for untruncated bell nozzles up to area ratio 6100 at gamma = 1.2. Provides parametric optimization curves maximizing thrust coefficient under fixed length, surface area, or area-ratio constraints."
    ),
    "2024_Silva_Critical_Factors_Parabolic_Nozzle_Design_Performance.pdf": (
        "Rao parabolic MoC vs Fluent CFD parametric study",
        "Compares Method of Characteristics (MoC) parabolic nozzle designs against compressible Fluent CFD across varying throat circular-arc radii, exit angles, and nozzle length fractions. Quantifies how initial expansion arc curvature and exit wall angles govern isentropic losses, flow axiality, and specific impulse."
    ),
    "2023_Jones_Passive_Rocket_Diffuser_Testing_Performance_Similitude.pdf": (
        "Subscale nozzle contour modification for similitude",
        "Analyzes nozzle contour modification strategies for subscale rocket diffuser testing when full chamber pressure cannot be matched experimentally. Demonstrates empirically that preserving scaled mass flow rate and nozzle exit geometry—while altering throat area and exit Mach number—maintains passive diffuser similitude."
    ),

    # --- 02_Physics_Informed_Neural_Networks ---
    "2017_Raissi_Physics_Informed_Deep_Learning_Part_I.pdf": (
        "Foundational continuous/discrete-time PINNs",
        "Introduces Physics-Informed Neural Networks (PINNs) by embedding nonlinear PDE residuals computed via automatic differentiation directly into the neural network loss function alongside boundary and initial data. Establishes both continuous-time and implicit Runge-Kutta discrete-time formulations for Burgers, Schrodinger, and Navier-Stokes equations."
    ),
    "2019_Jagtap_Adaptive_activation_functions_accelerate_convergence_de.pdf": (
        "Scalable adaptive activation functions for PINNs",
        "Introduces a trainable scaling hyperparameter inside standard activation functions (tanh, ReLU, sigmoid, swish) to dynamically adapt activation slopes during PINN optimization. Accelerates convergence and improves accuracy on smooth and high-gradient PDE benchmarks including Burgers, Klein-Gordon, and Helmholtz equations."
    ),
    "2021_Wang_Understanding_and_Mitigating_Gradient_Flow_Pathologies.pdf": (
        "Gradient flow pathology & learning-rate annealing",
        "Diagnoses stiffness-induced unbalanced back-propagated gradients between PDE residual and boundary-condition losses in composite PINN objectives. Proposes a dynamic gradient-statistics learning-rate annealing algorithm and a residual-gated network architecture achieving 50-100x error reductions."
    ),
    "2019_Pang_fPINNs_Fractional_Physics_Informed_Neural_Networks.pdf": (
        "Fractional PDE PINNs & convergence error analysis",
        "Extends PINNs to space-time fractional advection-diffusion equations (fPINNs) by combining automatic differentiation for integer operators with Grunwald-Letnikov numerical discretization for fractional derivatives. Systematically decomposes total PINN error into discretization, sampling, approximation, and optimization components."
    ),
    "2024_Cassia_Godunov_Loss_Functions_Modelling_Hyperbolic_Conservatio.pdf": (
        "Finite-volume Godunov Riemann flux PINN loss",
        "Replaces invalid strong-form PDE residuals at shocks with a finite-volume Godunov loss built from approximate Riemann intercell fluxes for hyperbolic conservation laws. Enforces entropy-satisfying, non-oscillatory shock resolution on 2D compressible Euler Riemann problems."
    ),
    "2026_Gao_Efficient_Weak_Entropy_PINN_Solving_Hyperbolic.pdf": (
        "Weak-form + entropy-condition PINN via DFFT",
        "Formulates a Weak-Entropy PINN (WEPINN) enforcing integral weak conservation laws paired with entropy admissibility conditions and Discrete Fast Fourier Transform (DFFT) integration. Accurately captures sharp shock and rarefaction interactions in 1D/2D hyperbolic systems without artificial viscosity."
    ),
    "2026_Wei_Bridging_Computational_Fluid_Dynamics_Algorithm_Physics.pdf": (
        "SIMPLE velocity-pressure coupling for NS PINNs",
        "Embeds semi-implicit pressure-linked (SIMPLE) velocity and pressure correction residuals into the PINN loss alongside hybrid numerical-automatic differentiation. Resolves training instability in strongly nonlinear incompressible Navier-Stokes flows, solving lid-driven cavity at Re=20,000 data-free."
    ),
    "2024_Anandh_An_efficient_hp_Variational_PINNs_framework.pdf": (
        "Vector-valued hp-Variational PINNs (FastVPINNs)",
        "Extends tensor-accelerated FastVPINNs with bilinear geometric mappings to solve variational weak-form 2D incompressible Navier-Stokes forward and inverse problems. Achieves a 2x training speedup on complex domains including backward-facing step and lid-driven cavity flows."
    ),
    "2023_Wassing_Physics_informed_neural_networks_parametric_compressibl.pdf": (
        "Parametric compressible Euler PINNs + adaptive viscosity",
        "Solves stationary 2D parametric compressible Euler equations across subsonic and supersonic regimes using an adaptive artificial viscosity reduction schedule during training. Enables mesh-free parametric surrogate solutions over continuous Mach number and geometric parameter spaces."
    ),
    "2026_Anandan_Asymptotic_Preserving_Physics_Informed_Neural_Networks.pdf": (
        "Asymptotic-preserving low-Mach barotropic Euler PINN",
        "Constructs an asymptotic-preserving PINN (AP-PINN) using low-Mach asymptotic expansions, exact discrete Leray projections, and spectral elliptic solves for barotropic Euler equations. Eliminates stiffness across Mach numbers epsilon in [1e-3, 1e-1] where standard compressible Euler PINNs degrade."
    ),
    "2026_Gorard_BEACONS_Bounded_Error_Algebraically_Composable_Neural.pdf": (
        "Formally verified compositional PDE neural solvers",
        "Uses method-of-characteristics a priori bounds and algebraic composition of shallow neural networks (BEACONS) to guarantee worst-case L-infinity error bounds and conservation laws. Demonstrates bounded extrapolatory solutions for linear advection, Burgers, and 1D/2D compressible Euler equations."
    ),
    "2026_Oubarka_Weak_and_entropy_physics_informed_neural.pdf": (
        "Control-volume weak & entropy PINNs (WE-PINNs)",
        "Replaces pointwise strong-form residuals with space-time control-volume boundary flux integrals via the divergence theorem plus integral entropy inequalities. Establishes explicit L1 convergence rates via the Bouchut-Perthame framework and resolves shocks in Burgers, shallow-water, and compressible Euler tests."
    ),
    "2023_Hong_Continuous_and_discontinous_compressible_flows_convergi.pdf": (
        "Data-free Euler PINNs in converging-diverging nozzles",
        "Applies loss-weighted PINNs without external simulation data to solve steady and unsteady quasi-1D/2D compressible Euler equations in a converging-diverging nozzle. Recovers subsonic, fully supersonic, and normal-shock discontinuous flow branches solely from boundary pressure ratios."
    ),
    "2026_Mizuno_Physics_informed_neural_network_modeling_shock.pdf": (
        "EOS-consistent compressible Euler PINN for shocks",
        "Augments the compressible Euler mass, momentum, and energy PDE loss with an explicit Equation of State (EOS) residual while predicting density, velocity, temperature, and pressure simultaneously. Enforces thermodynamic consistency to capture sharp 1D normal shocks and 2D oblique shocks accurately."
    ),
    "2026_AndreSloan_Generalization_Bounds_Physics_Informed_Neural_Networks.pdf": (
        "Rademacher generalization bounds for Navier-Stokes PINNs",
        "Derives dimension-independent Rademacher complexity upper bounds on the generalization gap of unsupervised depth-2 PINNs solving (d+1)-dimensional incompressible Navier-Stokes equations. Links generalization error to kinematic viscosity and motivates novel fluid-dynamics activation functions validated on Taylor-Green vortices."
    ),

    # --- 03_Rocket_Nozzle_PINN_Hybrid ---
    "2026_Ikpaya_Physics_Informed_Machine_Learning_Compressible_Nozzle.pdf": (
        "PIML & PINN review for compressible nozzle flows",
        "Reviews Physics-Informed Neural Networks, DeepONet, and extended PINNs applied to compressible nozzle shock structures, loss weighting, and artificial viscosity stabilization. Synthesizes forward subsonic/supersonic prediction, sparse sensor reconstruction, and inverse parameter estimation for industrial nozzle design."
    ),
    "2026_Zeng_PINN_LPCDD_Physics_Informed_Neural_Network.pdf": (
        "Learnable domain-decomposition PINN for multi-medium shocks",
        "Combines a sharp interface method with learnable sub-network domain decomposition (PINN-LPCDD), artificial-viscosity Euler equations, and scaling-invariance normalization. Resolves high-pressure-ratio shocks and contact discontinuities across multi-medium compressible gas interfaces."
    ),
    "2026_Cengizci_A_physics_informed_SUPG_stabilized_finite.pdf": (
        "SUPG-FEM + PINN hybrid for Mach 2-12 Euler shocks",
        "Couples SUPG-stabilized finite-element YZ-beta shock capturing with a post-processing PINN (PASSC) constrained by space-time control-volume conservation and entropy admissibility. Reduces mesh-scale shock oscillations across Mach 2.0 to 12.0 inviscid compressible Euler flows."
    ),
    "2026_Roohi_FlowMLLab_An_open_source_framework_reproducible.pdf": (
        "Open-source SciML aerospace & nozzle flow framework",
        "Presents FlowMLLab integrating CFD solvers with PINNs, POD-DeepONet, Geom-DeepONet, and Fourier Neural Operators across incompressible, compressible, and rarefied regimes. Includes dedicated aerospace workflows for nozzle flow prediction, airfoil shock/vortex identification, and supersonic body design."
    ),
    "2026_Zhao_Spatio_Temporal_Uncertainty_Modulated_Physics_Informed.pdf": (
        "Uncertainty-modulated PINN for strong shock waves",
        "Formulates Spatio-Temporal Uncertainty-Modulated PINN (UM-PINN) using aleatoric multi-task variance weighting, gradient spatial masks, and Quasi-Monte Carlo Sobol sampling to cure shock-induced gradient pathology. Resolves discontinuous compressible Euler solutions in 1D Sod, Shu-Osher, and 2D Riemann benchmarks."
    ),
    "2023_Molnar_Estimating_density_velocity_pressure_fields_supersonic.pdf": (
        "Physics-informed BOS for supersonic flow reconstruction",
        "Integrates Background-Oriented Schlieren (BOS) optical deflection data with compressible Euler and irrotationality PDE residuals inside a PINN to reconstruct full supersonic density, velocity, and pressure fields. Overcomes ill-posed inverse tomography ambiguity around supersonic shocks without synthetic smoothing."
    ),
    "2021_Cai_Physics_informed_neural_networks_PINNs_fluid.pdf": (
        "PINNs for fluid mechanics & supersonic inverse flows",
        "Surveys PINN formulations coupling Navier-Stokes and Euler conservation laws with sparse experimental or schlieren/PIV data for forward and inverse aerodynamics. Highlights compressible supersonic flow inference alongside 3D wake reconstruction and ill-posed boundary identification."
    ),
    "2026_Ghoreishi_Physics_informed_neural_network_weighted_loss.pdf": (
        "Weighted-loss hard-constraint PINN for nozzle & Euler shocks",
        "Proposes WHC-PINN combining gradient-weighted loss balancing and hard boundary enforcement on the conservative compressible Euler equations. Accurately captures shock locations in both Riemann shock-tube IVPs and converging-diverging nozzle BVPs under a unified formulation."
    ),
    "2024_Coulaud_Investigations_on_Physics_Informed_Neural_Networks.pdf": (
        "Parametric surrogate PINNs & RANS data assimilation",
        "Evaluates PINNs for aerodynamic parametric surrogate modeling, multiphysics coupling, and turbulence quantity inference via RANS data assimilation. Analyzes robustness, loss conditioning, and accuracy limits for external and internal aerodynamic design workflows."
    ),
    "2026_Rohlfs_Quantitative_schlieren_physics_informed_neural_networks.pdf": (
        "Quantitative schlieren PINN anchored by Rankine-Hugoniot",
        "Introduces Physics-Informed Quantitative Schlieren (PIQS), coupling schlieren image intensity gradients with Euler PDEs and Rankine-Hugoniot shock jump relations to infer unknown optical calibration factors. Recovers supersonic density fields (R^2 > 0.99) in Mach 2 shock-wave/boundary-layer interactions and supersonic projectiles."
    ),
    "2025_Roohi_Deep_Learning_Surrogates_Gas_Dynamics_Physics.pdf": (
        "Physics-informed deep surrogates for CD nozzles & shocks",
        "Develops deep-learning surrogates with physics-informed feature engineering for Rayleigh, Fanno, oblique shock, unsteady shock tube, and converging-diverging nozzle gas dynamics. Replaces iterative transcendental Mach-area and shock relation root-finding with instantaneous physically consistent predictions."
    ),
    "2025_Lei_Discontinuity_aware_KAN_based_physics_informed.pdf": (
        "Discontinuity-aware KAN PINN for supersonic shocks",
        "Introduces DPINN combining Kolmogorov-Arnold Networks (KAN), adaptive Fourier-feature embeddings, geometric mesh transformation, and learnable local artificial viscosity. Mitigates spectral bias to accurately capture shock discontinuities in Burgers, Riemann, and transonic/supersonic aerodynamic flows."
    ),
    "2024_Buhendwa_Data_driven_shape_inference_three_dimensional.pdf": (
        "3D supersonic shape inference: ODIL + JAX-Fluids vs PINNs",
        "Combines Optimizing a Discrete Loss (ODIL) with differentiable shock-capturing JAX-Fluids CFD and level-set immersed boundaries for 3D steady supersonic obstacle shape inference. Benchmarks parametric and free-form supersonic shape reconstruction directly against PINN solvers."
    ),
    "2025_Peyvan_Fusion_DeepONet_Data_Efficient_Neural_Operator.pdf": (
        "Fusion-DeepONet for nozzle & hypersonic flow surrogates",
        "Proposes Fusion-DeepONet with derivative-enhanced losses trained on high-order entropy-stable DGSEM data to predict geometry-dependent hypersonic reentry and supersonic converging-diverging nozzle flows. Outperforms MeshGraphNet and FNO on irregular grids with far fewer parameters for rapid shape optimization."
    ),
    "2022_Li_Machine_Learning_Aerodynamic_Shape_Optimization.pdf": (
        "Comprehensive review of ML & PINNs in aerodynamic shape optimization",
        "Reviews machine-learning integration across geometric parameterization, surrogate CFD/Euler/RANS flow prediction, and gradient/surrogate-based optimization architectures. Details how physics-informed networks and deep surrogates accelerate high-dimensional compressible aerodynamic shape optimization."
    ),
}


def main():
    data = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    downloaded = data["downloaded"]

    # Sort cleanly by Folder then Year desc then Filename
    downloaded.sort(key=lambda r: (r["Folder"], -(int(r["Year"]) if str(r["Year"]).isdigit() else 0), r["Filename"]))

    # 1. Write paper_manifest.csv
    csv_path = ROOT_DIR / "paper_manifest.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Category", "Filename", "Title", "Authors", "Year", "Source_URL", "Core_Focus"])
        for r in downloaded:
            focus, _ = CURATED_NOTES.get(r["Filename"], ("Compressible Flow / PINN Research", ""))
            writer.writerow([
                r["Category"],
                r["Filename"],
                r["Title"],
                r["Authors"],
                r["Year"],
                r["Source_URL"],
                focus,
            ])

    # 2. Write Literature_Overview.md
    folders = [
        ("01_Rocket_Nozzle_Optimization", "Category 1: Rocket Nozzle Optimization (Aerospace & CFD Focus)"),
        ("02_Physics_Informed_Neural_Networks", "Category 2: Physics-Informed Neural Networks (Core ML & PDE Solver Focus)"),
        ("03_Rocket_Nozzle_PINN_Hybrid", "Category 3: Hybrid / Combined Studies (PINNs for Nozzles, Supersonic Flows & Shape Optimization)"),
    ]

    lines = [
        "# Rocket Nozzle Optimization & Physics-Informed Neural Networks (PINNs) — Literature Overview",
        "",
        f"**Total Verified Open-Access PDFs:** {len(downloaded)}",
        "**Manifest:** [paper_manifest.csv](paper_manifest.csv)",
        "",
    ]

    for folder, heading in folders:
        group = [r for r in downloaded if r["Folder"] == folder]
        lines.append(f"## {heading} ({len(group)} papers)")
        lines.append("")
        for idx, r in enumerate(group, 1):
            focus, takeaway = CURATED_NOTES.get(
                r["Filename"],
                ("Compressible Flow / PINN Research", r.get("Abstract", "See PDF for full methodology.")),
            )
            rel_link = f"{folder}/{r['Filename']}"
            lines.append(f"### {idx}. {r['Title']} ({r['Year']})")
            lines.append(f"- **File:** [{r['Filename']}]({rel_link}) | **Source:** {r['Source']} ([Link]({r['Source_URL']}))")
            lines.append(f"- **Authors:** {r['Authors']}")
            lines.append(f"- **Core Focus:** {focus}")
            lines.append(f"- **Methodology & Governing Equations Takeaway:** {takeaway}")
            lines.append("")

    # Also document paywalled papers encountered
    paywalled = data.get("paywalled", [])
    if paywalled:
        lines.append("## Papers Excluded Due to Paywalls / Non-PDF Access (HTTP 403 or HTML Gate)")
        lines.append("")
        for p in paywalled:
            lines.append(f"- **[{p['Category']}]** {p['Title']} ({p['Year']}) — {p['Authors']} — `{p['Reason']}` — {p['Source_URL']}")
        lines.append("")

    md_path = ROOT_DIR / "Literature_Overview.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {csv_path} ({len(downloaded)} rows) and {md_path}")


if __name__ == "__main__":
    main()
