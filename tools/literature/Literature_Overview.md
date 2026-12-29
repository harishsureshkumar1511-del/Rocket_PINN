# Rocket Nozzle Optimization & Physics-Informed Neural Networks (PINNs) — Literature Overview

**Total Verified Open-Access PDFs:** 45 (15 per category)
**Manifest:** [paper_manifest.csv](paper_manifest.csv)

## Category 1: Rocket Nozzle Optimization (Aerospace & CFD Focus) (15 papers)

### 1. Design Optimization for Early Natural Transition Over High-Speed Axisymmetric Configurations (2025)
- **File:** [2025_Paredes_Design_Optimization_Early_Natural_Transition_Over.pdf](01_Rocket_Nozzle_Optimization/2025_Paredes_Design_Optimization_Early_Natural_Transition_Over.pdf) | **Source:** NASA NTRS ([Link](https://ntrs.nasa.gov/api/citations/20250005624/downloads/Paredes_Aviation_2025.pdf))
- **Authors:** Pedro Paredes ; Kevin E Jacobson; W Kyle Anderson; Boris Diskin; Ethan Vogel; Meelan M Choudhari
- **Core Focus:** Adjoint CFD + linear stability boundary-layer design
- **Methodology & Governing Equations Takeaway:** Combines discrete adjoint RANS/compressible CFD shape optimization with linear stability N-factor transition prediction for high-speed supersonic and hypersonic axisymmetric configurations. Modifies wall contours to control Mack first- and second-mode boundary-layer transition while preserving attached flow.

### 2. Aerospike nozzle contour design using Angelino’s method and CFD validation (2024)
- **File:** [2024_Silva_Aerospike_nozzle_contour_design_Angelino_s.pdf](01_Rocket_Nozzle_Optimization/2024_Silva_Aerospike_nozzle_contour_design_Angelino_s.pdf) | **Source:** OpenAlex ([Link](https://link.springer.com/content/pdf/10.1007/s44245-024-00063-6.pdf))
- **Authors:** João C. Silva; Francisco Miguel Ribeiro Proença Brojo
- **Core Focus:** Angelino method linear aerospike & RANS CFD
- **Methodology & Governing Equations Takeaway:** Generates linear aerospike contours via Angelino's rapid expansion method for an exit Mach number of 4.16 and compares inviscid Euler against viscous realizable k-epsilon RANS simulations. Demonstrates altitude-compensating specific impulse behavior across overexpanded and underexpanded operating regimes.

### 3. Critical Factors in Parabolic Nozzle Design and Performance Analysis with CFD (2024)
- **File:** [2024_Silva_Critical_Factors_Parabolic_Nozzle_Design_Performance.pdf](01_Rocket_Nozzle_Optimization/2024_Silva_Critical_Factors_Parabolic_Nozzle_Design_Performance.pdf) | **Source:** OpenAlex ([Link](https://link.springer.com/content/pdf/10.1007/s42493-024-00123-9.pdf))
- **Authors:** J. Silva; Francisco Miguel Ribeiro Proença Brojo
- **Core Focus:** Rao parabolic MoC vs Fluent CFD parametric study
- **Methodology & Governing Equations Takeaway:** Compares Method of Characteristics (MoC) parabolic nozzle designs against compressible Fluent CFD across varying throat circular-arc radii, exit angles, and nozzle length fractions. Quantifies how initial expansion arc curvature and exit wall angles govern isentropic losses, flow axiality, and specific impulse.

### 4. A shape design optimization methodology based on the method of characteristics for rocket nozzles (2023)
- **File:** [2023_Fernandes_A_shape_design_optimization_methodology_based.pdf](01_Rocket_Nozzle_Optimization/2023_Fernandes_A_shape_design_optimization_methodology_based.pdf) | **Source:** OpenAlex ([Link](https://link.springer.com/content/pdf/10.1007/s12567-023-00511-1.pdf))
- **Authors:** Tiago Fernandes; Alain Souza; Frederico Afonso
- **Core Focus:** Free-form deformation + 2D MoC & SU2 Euler SBO
- **Methodology & Governing Equations Takeaway:** Parameterizes rocket nozzle contours with free-form deformation (FFD) and maximizes thrust coefficient using a 2D Method of Characteristics (MoC) solver for rapid preliminary design. Cross-validates the optimal contours against surrogate-based optimization (SBO) coupled with high-fidelity SU2 compressible Euler simulations.

### 5. Passive Rocket Diffuser Testing: Performance Similitude Via Nozzle Contour Modification (2023)
- **File:** [2023_Jones_Passive_Rocket_Diffuser_Testing_Performance_Similitude.pdf](01_Rocket_Nozzle_Optimization/2023_Jones_Passive_Rocket_Diffuser_Testing_Performance_Similitude.pdf) | **Source:** NASA NTRS ([Link](https://ntrs.nasa.gov/api/citations/20230004248/downloads/NASA%20TM%20X-9471.pdf))
- **Authors:** Daniel R. Jones
- **Core Focus:** Subscale nozzle contour modification for similitude
- **Methodology & Governing Equations Takeaway:** Analyzes nozzle contour modification strategies for subscale rocket diffuser testing when full chamber pressure cannot be matched experimentally. Demonstrates empirically that preserving scaled mass flow rate and nozzle exit geometry—while altering throat area and exit Mach number—maintains passive diffuser similitude.

### 6. DESIGN AND ANALYSIS OF AEROSPIKE BELL NOZZLE TO IMPROVE THRUST IN ROCKET ENGINE (2022)
- **File:** [2022_Sriganapathy_DESIGN_AND_ANALYSIS_AEROSPIKE_BELL_NOZZLE.pdf](01_Rocket_Nozzle_Optimization/2022_Sriganapathy_DESIGN_AND_ANALYSIS_AEROSPIKE_BELL_NOZZLE.pdf) | **Source:** OpenAlex ([Link](https://doi.org/10.17148/iarjset.2022.9607))
- **Authors:** A J Sriganapathy; Makudesh Arjun Kumar. A; R Diwakar.
- **Core Focus:** Dimpled aerospike-bell hybrid RANS CFD
- **Methodology & Governing Equations Takeaway:** Modifies an aerospike nozzle with an external bell section and surface dimples modeled in CATIA V5 and solved via ANSYS Fluent RANS CFD. Evaluates how dimple-induced boundary-layer turbulence delays flow separation to increase exit velocity, mass flow rate, and thrust.

### 7. Adjoint-Based Mesh Adaptation and Shape Optimization for Simulations with Propulsion (2019)
- **File:** [2019_Nemec_Adjoint_Based_Mesh_Adaptation_Shape_Optimization.pdf](01_Rocket_Nozzle_Optimization/2019_Nemec_Adjoint_Based_Mesh_Adaptation_Shape_Optimization.pdf) | **Source:** OpenAlex ([Link](https://ntrs.nasa.gov/api/citations/20190026552/downloads/20190026552.pdf))
- **Authors:** Marian Nemec; David Rodriguez; Michael J. Aftosmis
- **Core Focus:** Discrete adjoint Euler propulsion optimization
- **Methodology & Governing Equations Takeaway:** Formulates adjoint-consistent permeable boundary conditions and mass-flow-rate functionals for the steady 3D compressible Euler equations to drive goal-oriented mesh adaptation and shape optimization. Examines shrouded supersonic nozzle trade-offs between maximizing propulsion performance and minimizing nearfield shock signatures.

### 8. Novell Application of CFD for Rocket Engine Nozzle Optimization (2018)
- **File:** [2018_Jger_Novell_Application_CFD_Rocket_Engine_Nozzle.pdf](01_Rocket_Nozzle_Optimization/2018_Jger_Novell_Application_CFD_Rocket_Engine_Nozzle.pdf) | **Source:** OpenAlex ([Link](https://pp.bme.hu/tr/article/download/11490/7907))
- **Authors:** Csaba Jéger; Árpád Veress
- **Core Focus:** Parametric CFD contour optimization for bell nozzles
- **Methodology & Governing Equations Takeaway:** Constructs a coupled parametric CAD, structured mesh, and compressible CFD validation loop for converging-diverging conical and bell rocket nozzles at prescribed nozzle pressure ratios and lengths. Identifies contour parameters that minimize expansion losses and maximize deliverable thrust.

### 9. Analysis of Aerospike Nozzle Structural Contour Design Performance Optimization (2017)
- **File:** [2017_Chaudhari_Analysis_of_Aerospike_Nozzle_Structural_Contour.pdf](01_Rocket_Nozzle_Optimization/2017_Chaudhari_Analysis_of_Aerospike_Nozzle_Structural_Contour.pdf) | **Source:** OpenAlex ([Link](https://doi.org/10.22214/ijraset.2017.10144))
- **Authors:** Krunal C. Chaudhari
- **Core Focus:** Aerospike contour geometry & thrust-to-weight trade
- **Methodology & Governing Equations Takeaway:** Evaluates parabolic, cubical, and semi-cubical parabolic aerospike nozzle contours formed by circular arcs and polynomial expansions to maximize thrust at minimum structural mass. Relates wall geometry modifications to nozzle thrust, structural stress, and effective vehicle gross lift-off weight.

### 10. Multidisciplinary approach to linear aerospike nozzle optimization (1997)
- **File:** [1997_Korte_Multidisciplinary_approach_linear_aerospike_nozzle_opti.pdf](01_Rocket_Nozzle_Optimization/1997_Korte_Multidisciplinary_approach_linear_aerospike_nozzle_opti.pdf) | **Source:** OpenAlex ([Link](https://ntrs.nasa.gov/api/citations/20040105540/downloads/20040105540.pdf))
- **Authors:** John J. Korte; A. Salas; H. J. Dunn; Natalia M. Alexandrov; W. Follett; George Edgar Orient; Ali H. Hadid
- **Core Focus:** Aerospike CFD-FEA multidisciplinary design optimization
- **Methodology & Governing Equations Takeaway:** Couples nonlinear CFD thrust prediction with 3D finite-element structural weight and stress analysis under a multidisciplinary feasible (MDF) MDO architecture for linear aerospike nozzles. Demonstrates superior thrust-to-weight performance compared to sequential single-discipline aero-structural designs.

### 11. Application of Optimization Techniques to Design of Unconventional Rocket Nozzle Configurations (1996)
- **File:** [1996_Follett_Application_of_Optimization_Techniques_Design_Unconvent.pdf](01_Rocket_Nozzle_Optimization/1996_Follett_Application_of_Optimization_Techniques_Design_Unconvent.pdf) | **Source:** NASA NTRS ([Link](https://ntrs.nasa.gov/api/citations/19960029263/downloads/19960029263.pdf))
- **Authors:** Follett, W.; Ketchum, A.; Darian, A.; Hsu, Y.
- **Core Focus:** Genetic algorithm & Taguchi CFD nozzle optimization
- **Methodology & Governing Equations Takeaway:** Integrates CFD analysis with genetic algorithms, Taguchi orthogonal arrays, and streamline tracing to optimize 2D and 3D unconventional thrusters with super-elliptic throats and rectangular/sector exits. Demonstrates multi-parameter thrust optimization across five rocket nozzle case studies including X-33 linear aerospike configurations.

### 12. Optimization Methodology for Unconventional Rocket Nozzle Design (1996)
- **File:** [1996_Follett_Optimization_Methodology_Unconventional_Rocket_Nozzle_D.pdf](01_Rocket_Nozzle_Optimization/1996_Follett_Optimization_Methodology_Unconventional_Rocket_Nozzle_D.pdf) | **Source:** NASA NTRS ([Link](https://ntrs.nasa.gov/api/citations/19960029142/downloads/19960029142.pdf))
- **Authors:** Follett, W.
- **Core Focus:** 3D unconventional nozzle CFD & optimization algorithms
- **Methodology & Governing Equations Takeaway:** Couples CFD flowfield solvers and 3D streamline tracing with gradient-based, genetic, simplex, and response-surface optimization algorithms for non-axisymmetric bell-annular and X-33 linear aerospike nozzles. Compares convergence robustness and thrust maximization across rectangular and sector-shaped exit envelopes.

### 13. Investigation of Low-Reynolds-Number Rocket Nozzle Design Using PNS-Based Optimization Procedure (1996)
- **File:** [1996_Hussaini_Investigation_of_Low_Reynolds_Number_Rocket.pdf](01_Rocket_Nozzle_Optimization/1996_Hussaini_Investigation_of_Low_Reynolds_Number_Rocket.pdf) | **Source:** NASA NTRS ([Link](https://ntrs.nasa.gov/api/citations/19970004933/downloads/19970004933.pdf))
- **Authors:** Hussaini, M. Moin; Korte, John J.
- **Core Focus:** Parabolized Navier-Stokes viscous nozzle optimization
- **Methodology & Governing Equations Takeaway:** Solves the parabolized Navier-Stokes (PNS) equations inside a direct CFD optimization loop to design low-Reynolds-number conical and contoured nozzles without relying on post-hoc inviscid Rao boundary-layer corrections. Achieves higher thrust coefficients by capturing thick laminar boundary-layer viscous effects during shape optimization.

### 14. Shape optimization governed by the Euler equations using an adjoint method (1993)
- **File:** [1993_Iollo_Shape_optimization_governed_Euler_equations_adjoint.pdf](01_Rocket_Nozzle_Optimization/1993_Iollo_Shape_optimization_governed_Euler_equations_adjoint.pdf) | **Source:** NASA NTRS ([Link](https://ntrs.nasa.gov/api/citations/19940015619/downloads/19940015619.pdf))
- **Authors:** Iollo, Angelo; Salas, Manuel D.; Taasan, Shlomo
- **Core Focus:** Continuous adjoint Euler equations with shocks
- **Methodology & Governing Equations Takeaway:** Derives the continuous adjoint (costate) equations for optimal shape design of a quasi-1D Laval nozzle governed by the steady compressible Euler equations with embedded shocks. Resolves the analytical singularity in costate sensitivity across shock discontinuities to enable gradient-based contour optimization.

### 15. Perfect bell nozzle parametric and optimization curves (1983)
- **File:** [1983_Tuttle_Perfect_bell_nozzle_parametric_optimization_curves.pdf](01_Rocket_Nozzle_Optimization/1983_Tuttle_Perfect_bell_nozzle_parametric_optimization_curves.pdf) | **Source:** OpenAlex ([Link](https://ntrs.nasa.gov/api/citations/19830016278/downloads/19830016278.pdf))
- **Authors:** J. L. Tuttle; D. H. Blount
- **Core Focus:** Method of Characteristics bell nozzle thrust curves
- **Methodology & Governing Equations Takeaway:** Computes axisymmetric Method of Characteristics (MoC) inviscid contours with wall-friction drag corrections for untruncated bell nozzles up to area ratio 6100 at gamma = 1.2. Provides parametric optimization curves maximizing thrust coefficient under fixed length, surface area, or area-ratio constraints.

## Category 2: Physics-Informed Neural Networks (Core ML & PDE Solver Focus) (15 papers)

### 1. Asymptotic-Preserving Physics-Informed Neural Networks for barotropic Euler equations in the weakly compressible regime (2026)
- **File:** [2026_Anandan_Asymptotic_Preserving_Physics_Informed_Neural_Networks.pdf](02_Physics_Informed_Neural_Networks/2026_Anandan_Asymptotic_Preserving_Physics_Informed_Neural_Networks.pdf) | **Source:** arXiv ([Link](https://arxiv.org/pdf/2612.06590v1))
- **Authors:** Megala Anandan
- **Core Focus:** Asymptotic-preserving low-Mach barotropic Euler PINN
- **Methodology & Governing Equations Takeaway:** Constructs an asymptotic-preserving PINN (AP-PINN) using low-Mach asymptotic expansions, exact discrete Leray projections, and spectral elliptic solves for barotropic Euler equations. Eliminates stiffness across Mach numbers epsilon in [1e-3, 1e-1] where standard compressible Euler PINNs degrade.

### 2. Generalization Bounds for Physics-Informed Neural Networks for the Incompressible Navier-Stokes Equations (2026)
- **File:** [2026_AndreSloan_Generalization_Bounds_Physics_Informed_Neural_Networks.pdf](02_Physics_Informed_Neural_Networks/2026_AndreSloan_Generalization_Bounds_Physics_Informed_Neural_Networks.pdf) | **Source:** arXiv ([Link](https://arxiv.org/pdf/2603.23072v1))
- **Authors:** Sebastien Andre-Sloan; Dibyakanti Kumar; Alejandro F Frangi; Anirbit Mukherjee
- **Core Focus:** Rademacher generalization bounds for Navier-Stokes PINNs
- **Methodology & Governing Equations Takeaway:** Derives dimension-independent Rademacher complexity upper bounds on the generalization gap of unsupervised depth-2 PINNs solving (d+1)-dimensional incompressible Navier-Stokes equations. Links generalization error to kinematic viscosity and motivates novel fluid-dynamics activation functions validated on Taylor-Green vortices.

### 3. Efficient Weak-Entropy PINN for Solving Hyperbolic Conservation Laws (2026)
- **File:** [2026_Gao_Efficient_Weak_Entropy_PINN_Solving_Hyperbolic.pdf](02_Physics_Informed_Neural_Networks/2026_Gao_Efficient_Weak_Entropy_PINN_Solving_Hyperbolic.pdf) | **Source:** arXiv ([Link](https://arxiv.org/pdf/2608.10389v1))
- **Authors:** Qi Gao; Kuang Huang; Xuan Di
- **Core Focus:** Weak-form + entropy-condition PINN via DFFT
- **Methodology & Governing Equations Takeaway:** Formulates a Weak-Entropy PINN (WEPINN) enforcing integral weak conservation laws paired with entropy admissibility conditions and Discrete Fast Fourier Transform (DFFT) integration. Accurately captures sharp shock and rarefaction interactions in 1D/2D hyperbolic systems without artificial viscosity.

### 4. BEACONS: Bounded-Error, Algebraically-Composable Neural Solvers for Partial Differential Equations (2026)
- **File:** [2026_Gorard_BEACONS_Bounded_Error_Algebraically_Composable_Neural.pdf](02_Physics_Informed_Neural_Networks/2026_Gorard_BEACONS_Bounded_Error_Algebraically_Composable_Neural.pdf) | **Source:** arXiv ([Link](https://arxiv.org/pdf/2602.14853v1))
- **Authors:** Jonathan Gorard; Ammar Hakim; James Juno
- **Core Focus:** Formally verified compositional PDE neural solvers
- **Methodology & Governing Equations Takeaway:** Uses method-of-characteristics a priori bounds and algebraic composition of shallow neural networks (BEACONS) to guarantee worst-case L-infinity error bounds and conservation laws. Demonstrates bounded extrapolatory solutions for linear advection, Burgers, and 1D/2D compressible Euler equations.

### 5. Physics-informed neural network modeling of shock waves by appropriately incorporating equation of state (2026)
- **File:** [2026_Mizuno_Physics_informed_neural_network_modeling_shock.pdf](02_Physics_Informed_Neural_Networks/2026_Mizuno_Physics_informed_neural_network_modeling_shock.pdf) | **Source:** OpenAlex ([Link](https://www.nature.com/articles/s41598-026-35369-w_reference.pdf))
- **Authors:** Yusuke Mizuno; Takashi Misaka; Yoshiyuki Furukawa
- **Core Focus:** EOS-consistent compressible Euler PINN for shocks
- **Methodology & Governing Equations Takeaway:** Augments the compressible Euler mass, momentum, and energy PDE loss with an explicit Equation of State (EOS) residual while predicting density, velocity, temperature, and pressure simultaneously. Enforces thermodynamic consistency to capture sharp 1D normal shocks and 2D oblique shocks accurately.

### 6. Weak and entropy physics-informed neural networks for conservation laws (2026)
- **File:** [2026_Oubarka_Weak_and_entropy_physics_informed_neural.pdf](02_Physics_Informed_Neural_Networks/2026_Oubarka_Weak_and_entropy_physics_informed_neural.pdf) | **Source:** arXiv ([Link](https://arxiv.org/pdf/2603.24819v2))
- **Authors:** Ismail Oubarka; Imad Kissami; Mohamed Boubekeur; Fayssal Benkhaldoun; Aziz Madrane; Zakaria Saadi
- **Core Focus:** Control-volume weak & entropy PINNs (WE-PINNs)
- **Methodology & Governing Equations Takeaway:** Replaces pointwise strong-form residuals with space-time control-volume boundary flux integrals via the divergence theorem plus integral entropy inequalities. Establishes explicit L1 convergence rates via the Bouchut-Perthame framework and resolves shocks in Burgers, shallow-water, and compressible Euler tests.

### 7. Bridging Computational Fluid Dynamics Algorithm and Physics-Informed Learning: SIMPLE-PINN for Incompressible Navier-Stokes Equations (2026)
- **File:** [2026_Wei_Bridging_Computational_Fluid_Dynamics_Algorithm_Physics.pdf](02_Physics_Informed_Neural_Networks/2026_Wei_Bridging_Computational_Fluid_Dynamics_Algorithm_Physics.pdf) | **Source:** arXiv ([Link](https://arxiv.org/pdf/2603.24013v1))
- **Authors:** Chang Wei; Yuchen Fan; Chin Chun Ooi; Jian Cheng Wong; Heyang Wang; Pao-Hsiung Chiu
- **Core Focus:** SIMPLE velocity-pressure coupling for NS PINNs
- **Methodology & Governing Equations Takeaway:** Embeds semi-implicit pressure-linked (SIMPLE) velocity and pressure correction residuals into the PINN loss alongside hybrid numerical-automatic differentiation. Resolves training instability in strongly nonlinear incompressible Navier-Stokes flows, solving lid-driven cavity at Re=20,000 data-free.

### 8. An efficient hp-Variational PINNs framework for incompressible Navier-Stokes equations (2024)
- **File:** [2024_Anandh_An_efficient_hp_Variational_PINNs_framework.pdf](02_Physics_Informed_Neural_Networks/2024_Anandh_An_efficient_hp_Variational_PINNs_framework.pdf) | **Source:** arXiv ([Link](https://arxiv.org/pdf/2409.04143v1))
- **Authors:** Thivin Anandh; Divij Ghose; Ankit Tyagi; Abhineet Gupta; Suranjan Sarkar; Sashikumaar Ganesan
- **Core Focus:** Vector-valued hp-Variational PINNs (FastVPINNs)
- **Methodology & Governing Equations Takeaway:** Extends tensor-accelerated FastVPINNs with bilinear geometric mappings to solve variational weak-form 2D incompressible Navier-Stokes forward and inverse problems. Achieves a 2x training speedup on complex domains including backward-facing step and lid-driven cavity flows.

### 9. Godunov Loss Functions for Modelling of Hyperbolic Conservation Laws (2024)
- **File:** [2024_Cassia_Godunov_Loss_Functions_Modelling_Hyperbolic_Conservatio.pdf](02_Physics_Informed_Neural_Networks/2024_Cassia_Godunov_Loss_Functions_Modelling_Hyperbolic_Conservatio.pdf) | **Source:** arXiv ([Link](https://arxiv.org/pdf/2405.11674v3))
- **Authors:** R. G. Cassia; R. R. Kerswell
- **Core Focus:** Finite-volume Godunov Riemann flux PINN loss
- **Methodology & Governing Equations Takeaway:** Replaces invalid strong-form PDE residuals at shocks with a finite-volume Godunov loss built from approximate Riemann intercell fluxes for hyperbolic conservation laws. Enforces entropy-satisfying, non-oscillatory shock resolution on 2D compressible Euler Riemann problems.

### 10. Continuous and discontinous compressible flows in a converging-diverging channel solved by physics-informed neural networks without data (2023)
- **File:** [2023_Hong_Continuous_and_discontinous_compressible_flows_convergi.pdf](02_Physics_Informed_Neural_Networks/2023_Hong_Continuous_and_discontinous_compressible_flows_convergi.pdf) | **Source:** arXiv ([Link](https://arxiv.org/pdf/2306.11749v2))
- **Authors:** Liang Hong; Song Zilong; Zhao Chong; Bian Xin
- **Core Focus:** Data-free Euler PINNs in converging-diverging nozzles
- **Methodology & Governing Equations Takeaway:** Applies loss-weighted PINNs without external simulation data to solve steady and unsteady quasi-1D/2D compressible Euler equations in a converging-diverging nozzle. Recovers subsonic, fully supersonic, and normal-shock discontinuous flow branches solely from boundary pressure ratios.

### 11. Physics-informed neural networks for parametric compressible Euler equations (2023)
- **File:** [2023_Wassing_Physics_informed_neural_networks_parametric_compressibl.pdf](02_Physics_Informed_Neural_Networks/2023_Wassing_Physics_informed_neural_networks_parametric_compressibl.pdf) | **Source:** OpenAlex ([Link](https://arxiv.org/pdf/2307.14045))
- **Authors:** Simon Wassing; Stefan Langer; Philipp Bekemeyer
- **Core Focus:** Parametric compressible Euler PINNs + adaptive viscosity
- **Methodology & Governing Equations Takeaway:** Solves stationary 2D parametric compressible Euler equations across subsonic and supersonic regimes using an adaptive artificial viscosity reduction schedule during training. Enables mesh-free parametric surrogate solutions over continuous Mach number and geometric parameter spaces.

### 12. Understanding and Mitigating Gradient Flow Pathologies in Physics-Informed Neural Networks (2021)
- **File:** [2021_Wang_Understanding_and_Mitigating_Gradient_Flow_Pathologies.pdf](02_Physics_Informed_Neural_Networks/2021_Wang_Understanding_and_Mitigating_Gradient_Flow_Pathologies.pdf) | **Source:** OpenAlex ([Link](https://arxiv.org/pdf/2001.04536))
- **Authors:** Sifan Wang; Yujun Teng; Paris G. Perdikaris
- **Core Focus:** Gradient flow pathology & learning-rate annealing
- **Methodology & Governing Equations Takeaway:** Diagnoses stiffness-induced unbalanced back-propagated gradients between PDE residual and boundary-condition losses in composite PINN objectives. Proposes a dynamic gradient-statistics learning-rate annealing algorithm and a residual-gated network architecture achieving 50-100x error reductions.

### 13. Adaptive activation functions accelerate convergence in deep and physics-informed neural networks (2019)
- **File:** [2019_Jagtap_Adaptive_activation_functions_accelerate_convergence_de.pdf](02_Physics_Informed_Neural_Networks/2019_Jagtap_Adaptive_activation_functions_accelerate_convergence_de.pdf) | **Source:** arXiv ([Link](https://arxiv.org/pdf/1906.01170v1.pdf))
- **Authors:** Ameya D. Jagtap; George Em Karniadakis
- **Core Focus:** Scalable adaptive activation functions for PINNs
- **Methodology & Governing Equations Takeaway:** Introduces a trainable scaling hyperparameter inside standard activation functions (tanh, ReLU, sigmoid, swish) to dynamically adapt activation slopes during PINN optimization. Accelerates convergence and improves accuracy on smooth and high-gradient PDE benchmarks including Burgers, Klein-Gordon, and Helmholtz equations.

### 14. fPINNs: Fractional Physics-Informed Neural Networks (2019)
- **File:** [2019_Pang_fPINNs_Fractional_Physics_Informed_Neural_Networks.pdf](02_Physics_Informed_Neural_Networks/2019_Pang_fPINNs_Fractional_Physics_Informed_Neural_Networks.pdf) | **Source:** OpenAlex ([Link](https://arxiv.org/pdf/1811.08967))
- **Authors:** Guofei Pang; Lu Lu; George Em Karniadakis
- **Core Focus:** Fractional PDE PINNs & convergence error analysis
- **Methodology & Governing Equations Takeaway:** Extends PINNs to space-time fractional advection-diffusion equations (fPINNs) by combining automatic differentiation for integer operators with Grunwald-Letnikov numerical discretization for fractional derivatives. Systematically decomposes total PINN error into discretization, sampling, approximation, and optimization components.

### 15. Physics Informed Deep Learning (Part I): Data-driven Solutions of Nonlinear Partial Differential Equations (2017)
- **File:** [2017_Raissi_Physics_Informed_Deep_Learning_Part_I.pdf](02_Physics_Informed_Neural_Networks/2017_Raissi_Physics_Informed_Deep_Learning_Part_I.pdf) | **Source:** arXiv ([Link](https://arxiv.org/pdf/1711.10561v1.pdf))
- **Authors:** Maziar Raissi; Paris Perdikaris; George Em Karniadakis
- **Core Focus:** Foundational continuous/discrete-time PINNs
- **Methodology & Governing Equations Takeaway:** Introduces Physics-Informed Neural Networks (PINNs) by embedding nonlinear PDE residuals computed via automatic differentiation directly into the neural network loss function alongside boundary and initial data. Establishes both continuous-time and implicit Runge-Kutta discrete-time formulations for Burgers, Schrodinger, and Navier-Stokes equations.

## Category 3: Hybrid / Combined Studies (PINNs for Nozzles, Supersonic Flows & Shape Optimization) (15 papers)

### 1. A physics-informed SUPG-stabilized finite element framework with shock-capturing for simulating inviscid high-speed flows around a cylinder (2026)
- **File:** [2026_Cengizci_A_physics_informed_SUPG_stabilized_finite.pdf](03_Rocket_Nozzle_PINN_Hybrid/2026_Cengizci_A_physics_informed_SUPG_stabilized_finite.pdf) | **Source:** arXiv ([Link](https://arxiv.org/pdf/2608.14883v1))
- **Authors:** Süleyman Cengizci; Ömür Uğur
- **Core Focus:** SUPG-FEM + PINN hybrid for Mach 2-12 Euler shocks
- **Methodology & Governing Equations Takeaway:** Couples SUPG-stabilized finite-element YZ-beta shock capturing with a post-processing PINN (PASSC) constrained by space-time control-volume conservation and entropy admissibility. Reduces mesh-scale shock oscillations across Mach 2.0 to 12.0 inviscid compressible Euler flows.

### 2. Physics-informed neural network with weighted loss and hard constraints for hyperbolic conservation laws (2026)
- **File:** [2026_Ghoreishi_Physics_informed_neural_network_weighted_loss.pdf](03_Rocket_Nozzle_PINN_Hybrid/2026_Ghoreishi_Physics_informed_neural_network_weighted_loss.pdf) | **Source:** OpenAlex ([Link](https://www.nature.com/articles/s41598-025-34263-1_reference.pdf))
- **Authors:** Mahshid Sadat Ghoreishi; Hamid Naderan
- **Core Focus:** Weighted-loss hard-constraint PINN for nozzle & Euler shocks
- **Methodology & Governing Equations Takeaway:** Proposes WHC-PINN combining gradient-weighted loss balancing and hard boundary enforcement on the conservative compressible Euler equations. Accurately captures shock locations in both Riemann shock-tube IVPs and converging-diverging nozzle BVPs under a unified formulation.

### 3. Physics-Informed Machine Learning for Compressible Nozzle Flow Simulation: A Review of Advances and Research Opportunities (2026)
- **File:** [2026_Ikpaya_Physics_Informed_Machine_Learning_Compressible_Nozzle.pdf](03_Rocket_Nozzle_PINN_Hybrid/2026_Ikpaya_Physics_Informed_Machine_Learning_Compressible_Nozzle.pdf) | **Source:** OpenAlex ([Link](https://eajournals.org/ijeats/wp-content/uploads/sites/55/2026/06/Physics-Informed-Machine-Learning.pdf))
- **Authors:** Ikpaya David Ikpaya; Mallum Idris Mambula; Usman Abdulrahman Sunday; Abdulsalam Anave Sidiqat; Adam Muhammed Danjuma; Yahaya Hassan; Ibrahim Abass; Ibrahim Abdullahi; Ahiaba Amaga William; Baslem Okohie
- **Core Focus:** PIML & PINN review for compressible nozzle flows
- **Methodology & Governing Equations Takeaway:** Reviews Physics-Informed Neural Networks, DeepONet, and extended PINNs applied to compressible nozzle shock structures, loss weighting, and artificial viscosity stabilization. Synthesizes forward subsonic/supersonic prediction, sparse sensor reconstruction, and inverse parameter estimation for industrial nozzle design.

### 4. Quantitative schlieren with physics-informed neural networks (2026)
- **File:** [2026_Rohlfs_Quantitative_schlieren_physics_informed_neural_networks.pdf](03_Rocket_Nozzle_PINN_Hybrid/2026_Rohlfs_Quantitative_schlieren_physics_informed_neural_networks.pdf) | **Source:** OpenAlex ([Link](https://link.springer.com/content/pdf/10.1007/s00348-026-04268-1.pdf))
- **Authors:** Lennart Rohlfs; Julien Weiss
- **Core Focus:** Quantitative schlieren PINN anchored by Rankine-Hugoniot
- **Methodology & Governing Equations Takeaway:** Introduces Physics-Informed Quantitative Schlieren (PIQS), coupling schlieren image intensity gradients with Euler PDEs and Rankine-Hugoniot shock jump relations to infer unknown optical calibration factors. Recovers supersonic density fields (R^2 > 0.99) in Mach 2 shock-wave/boundary-layer interactions and supersonic projectiles.

### 5. FlowMLLab: An open-source framework for reproducible computational-fluid-dynamics and scientific-machine-learning experiments (2026)
- **File:** [2026_Roohi_FlowMLLab_An_open_source_framework_reproducible.pdf](03_Rocket_Nozzle_PINN_Hybrid/2026_Roohi_FlowMLLab_An_open_source_framework_reproducible.pdf) | **Source:** arXiv ([Link](https://arxiv.org/pdf/2609.27975v2))
- **Authors:** Ehsan Roohi
- **Core Focus:** Open-source SciML aerospace & nozzle flow framework
- **Methodology & Governing Equations Takeaway:** Presents FlowMLLab integrating CFD solvers with PINNs, POD-DeepONet, Geom-DeepONet, and Fourier Neural Operators across incompressible, compressible, and rarefied regimes. Includes dedicated aerospace workflows for nozzle flow prediction, airfoil shock/vortex identification, and supersonic body design.

### 6. PINN-LPCDD: Physics-Informed Neural Network with Learnable and Physically Consistent Domain Decomposition for Compressible Multi-Medium Flows (2026)
- **File:** [2026_Zeng_PINN_LPCDD_Physics_Informed_Neural_Network.pdf](03_Rocket_Nozzle_PINN_Hybrid/2026_Zeng_PINN_LPCDD_Physics_Informed_Neural_Network.pdf) | **Source:** arXiv ([Link](https://arxiv.org/pdf/2610.22903v1))
- **Authors:** Weiheng Zeng; Hao Wang; Jiaxin Zhu; Kun Wang; Tiegang Liu; Chengliang Feng
- **Core Focus:** Learnable domain-decomposition PINN for multi-medium shocks
- **Methodology & Governing Equations Takeaway:** Combines a sharp interface method with learnable sub-network domain decomposition (PINN-LPCDD), artificial-viscosity Euler equations, and scaling-invariance normalization. Resolves high-pressure-ratio shocks and contact discontinuities across multi-medium compressible gas interfaces.

### 7. Spatio-Temporal Uncertainty-Modulated Physics-Informed Neural Networks for Solving Hyperbolic Conservation Laws with Strong Shocks (2026)
- **File:** [2026_Zhao_Spatio_Temporal_Uncertainty_Modulated_Physics_Informed.pdf](03_Rocket_Nozzle_PINN_Hybrid/2026_Zhao_Spatio_Temporal_Uncertainty_Modulated_Physics_Informed.pdf) | **Source:** arXiv ([Link](https://arxiv.org/pdf/2604.00029v2))
- **Authors:** Darui Zhao; Ze Tao; Fujun Liu
- **Core Focus:** Uncertainty-modulated PINN for strong shock waves
- **Methodology & Governing Equations Takeaway:** Formulates Spatio-Temporal Uncertainty-Modulated PINN (UM-PINN) using aleatoric multi-task variance weighting, gradient spatial masks, and Quasi-Monte Carlo Sobol sampling to cure shock-induced gradient pathology. Resolves discontinuous compressible Euler solutions in 1D Sod, Shu-Osher, and 2D Riemann benchmarks.

### 8. Discontinuity-aware KAN-based physics-informed neural networks (2025)
- **File:** [2025_Lei_Discontinuity_aware_KAN_based_physics_informed.pdf](03_Rocket_Nozzle_PINN_Hybrid/2025_Lei_Discontinuity_aware_KAN_based_physics_informed.pdf) | **Source:** arXiv ([Link](https://arxiv.org/pdf/2507.08338v2))
- **Authors:** Guoqiang Lei; D. Exposito; Xuerui Mao
- **Core Focus:** Discontinuity-aware KAN PINN for supersonic shocks
- **Methodology & Governing Equations Takeaway:** Introduces DPINN combining Kolmogorov-Arnold Networks (KAN), adaptive Fourier-feature embeddings, geometric mesh transformation, and learnable local artificial viscosity. Mitigates spectral bias to accurately capture shock discontinuities in Burgers, Riemann, and transonic/supersonic aerodynamic flows.

### 9. Fusion-DeepONet: A Data-Efficient Neural Operator for Geometry-Dependent Hypersonic and Supersonic Flows (2025)
- **File:** [2025_Peyvan_Fusion_DeepONet_Data_Efficient_Neural_Operator.pdf](03_Rocket_Nozzle_PINN_Hybrid/2025_Peyvan_Fusion_DeepONet_Data_Efficient_Neural_Operator.pdf) | **Source:** arXiv ([Link](https://arxiv.org/pdf/2501.01934v2.pdf))
- **Authors:** Ahmad Peyvan; Varun Kumar; George Em Karniadakis
- **Core Focus:** Fusion-DeepONet for nozzle & hypersonic flow surrogates
- **Methodology & Governing Equations Takeaway:** Proposes Fusion-DeepONet with derivative-enhanced losses trained on high-order entropy-stable DGSEM data to predict geometry-dependent hypersonic reentry and supersonic converging-diverging nozzle flows. Outperforms MeshGraphNet and FNO on irregular grids with far fewer parameters for rapid shape optimization.

### 10. Deep Learning Surrogates for Gas Dynamics: A Physics-Informed Pedagogical Approach (2025)
- **File:** [2025_Roohi_Deep_Learning_Surrogates_Gas_Dynamics_Physics.pdf](03_Rocket_Nozzle_PINN_Hybrid/2025_Roohi_Deep_Learning_Surrogates_Gas_Dynamics_Physics.pdf) | **Source:** arXiv ([Link](https://arxiv.org/pdf/2512.09193v1))
- **Authors:** Ehsan Roohi
- **Core Focus:** Physics-informed deep surrogates for CD nozzles & shocks
- **Methodology & Governing Equations Takeaway:** Develops deep-learning surrogates with physics-informed feature engineering for Rayleigh, Fanno, oblique shock, unsteady shock tube, and converging-diverging nozzle gas dynamics. Replaces iterative transcendental Mach-area and shock relation root-finding with instantaneous physically consistent predictions.

### 11. Data-driven shape inference in three-dimensional steady state supersonic flows using ODIL and JAX-Fluids (2024)
- **File:** [2024_Buhendwa_Data_driven_shape_inference_three_dimensional.pdf](03_Rocket_Nozzle_PINN_Hybrid/2024_Buhendwa_Data_driven_shape_inference_three_dimensional.pdf) | **Source:** arXiv ([Link](https://arxiv.org/pdf/2408.10094v2))
- **Authors:** Aaron B. Buhendwa; Deniz A. Bezgin; Petr Karnakov; Nikolaus A. Adams; Petros Koumoutsakos
- **Core Focus:** 3D supersonic shape inference: ODIL + JAX-Fluids vs PINNs
- **Methodology & Governing Equations Takeaway:** Combines Optimizing a Discrete Loss (ODIL) with differentiable shock-capturing JAX-Fluids CFD and level-set immersed boundaries for 3D steady supersonic obstacle shape inference. Benchmarks parametric and free-form supersonic shape reconstruction directly against PINN solvers.

### 12. Investigations on Physics-Informed Neural Networks for Aerodynamics (2024)
- **File:** [2024_Coulaud_Investigations_on_Physics_Informed_Neural_Networks.pdf](03_Rocket_Nozzle_PINN_Hybrid/2024_Coulaud_Investigations_on_Physics_Informed_Neural_Networks.pdf) | **Source:** OpenAlex ([Link](https://arxiv.org/pdf/2403.17470))
- **Authors:** Guillaume Coulaud; Maxime Le; Régis Duvigneau
- **Core Focus:** Parametric surrogate PINNs & RANS data assimilation
- **Methodology & Governing Equations Takeaway:** Evaluates PINNs for aerodynamic parametric surrogate modeling, multiphysics coupling, and turbulence quantity inference via RANS data assimilation. Analyzes robustness, loss conditioning, and accuracy limits for external and internal aerodynamic design workflows.

### 13. Estimating density, velocity, and pressure fields in supersonic flows using physics-informed BOS (2023)
- **File:** [2023_Molnar_Estimating_density_velocity_pressure_fields_supersonic.pdf](03_Rocket_Nozzle_PINN_Hybrid/2023_Molnar_Estimating_density_velocity_pressure_fields_supersonic.pdf) | **Source:** OpenAlex ([Link](https://arxiv.org/pdf/2208.04280))
- **Authors:** Joseph P. Molnar; L. Venkatakrishnan; Bryan Eric Schmidt; Timothy A. Sipkens; Samuel Jacobi Grauer
- **Core Focus:** Physics-informed BOS for supersonic flow reconstruction
- **Methodology & Governing Equations Takeaway:** Integrates Background-Oriented Schlieren (BOS) optical deflection data with compressible Euler and irrotationality PDE residuals inside a PINN to reconstruct full supersonic density, velocity, and pressure fields. Overcomes ill-posed inverse tomography ambiguity around supersonic shocks without synthetic smoothing.

### 14. Machine Learning in Aerodynamic Shape Optimization (2022)
- **File:** [2022_Li_Machine_Learning_Aerodynamic_Shape_Optimization.pdf](03_Rocket_Nozzle_PINN_Hybrid/2022_Li_Machine_Learning_Aerodynamic_Shape_Optimization.pdf) | **Source:** arXiv ([Link](https://arxiv.org/pdf/2202.07141v2.pdf))
- **Authors:** Jichao Li; Xiaosong Du; Joaquim R. R. A. Martins
- **Core Focus:** Comprehensive review of ML & PINNs in aerodynamic shape optimization
- **Methodology & Governing Equations Takeaway:** Reviews machine-learning integration across geometric parameterization, surrogate CFD/Euler/RANS flow prediction, and gradient/surrogate-based optimization architectures. Details how physics-informed networks and deep surrogates accelerate high-dimensional compressible aerodynamic shape optimization.

### 15. Physics-informed neural networks (PINNs) for fluid mechanics: A review (2021)
- **File:** [2021_Cai_Physics_informed_neural_networks_PINNs_fluid.pdf](03_Rocket_Nozzle_PINN_Hybrid/2021_Cai_Physics_informed_neural_networks_PINNs_fluid.pdf) | **Source:** arXiv ([Link](https://arxiv.org/pdf/2105.09506v1))
- **Authors:** Shengze Cai; Zhiping Mao; Zhicheng Wang; Minglang Yin; George Em Karniadakis
- **Core Focus:** PINNs for fluid mechanics & supersonic inverse flows
- **Methodology & Governing Equations Takeaway:** Surveys PINN formulations coupling Navier-Stokes and Euler conservation laws with sparse experimental or schlieren/PIV data for forward and inverse aerodynamics. Highlights compressible supersonic flow inference alongside 3D wake reconstruction and ill-posed boundary identification.

## Papers Excluded Due to Paywalls / Non-PDF Access (HTTP 403 or HTML Gate)

- **[Rocket Nozzle Optimization]** Design and Optimization of Aerospike nozzle using CFD (2017) — Naveen Kumar Kulandaiyappan; M Gopalsamy; A. Daniel Antony; R Krishnaraj; Chaparala B. V. Viswanadh — `HTTP 403` — https://doi.org/10.1088/1757-899x/247/1/012008
- **[Rocket Nozzle Optimization]** Adjoint Method for Shape Optimization in Real-Gas Flow Applications (2014) — Matteo Pini; Giacomo Persico; Davide Di Pasquale; S Rebay — `HTTP 403` — https://doi.org/10.1115/1.4028495
- **[Rocket Nozzle Optimization]** Optimization Methodology for Design of Three-Dimensional Rocket Nozzles (1995) — W. Follett; A. Ketchum; Yann-Fu Hsu — `HTTP 403` — https://doi.org/10.1115/imece1995-0960
- **[Rocket Nozzle Optimization]** Altitude-dependent performance analysis of bell, aerospike and Expansion-Deflection nozzles for Rotating Detonation Engines (2025) — Roland Hu — `HTTP 403` — https://doi.org/10.64336/001c.154674
- **[Rocket Nozzle Optimization]** Adjoint shape optimization of a duct for a wall jet film cooling setup (2021) — N N Kozyulin; M. S. Bobrov; Michael Yu. Hrebtov — `HTTP 403` — https://doi.org/10.1088/1742-6596/2119/1/012018
- **[Rocket Nozzle Optimization]** Computational Modeling and Dynamic Analysis of Transient Flowfields in Aerospike Nozzles (2025) — Khushi Piparava; Liwei Zhang — `HTTP 403` — https://doi.org/10.2514/6.2025-97997
- **[Rocket Nozzle Optimization]** Multi-stage nozzle-shape optimization for pulsed hydrogen–air detonation combustor (2017) — Francesco Ornano; James Braun; Bayindir Huseyin Saracoglu; Guillermo Paniagua — `HTTP 403` — https://doi.org/10.1177/1687814017690955
- **[Rocket Nozzle Optimization]** 2D numerical modeling for plasma-assisted CO 2 pooling in supersonic nozzles: importance of a proper nozzle contour design (2021) — Maryam Khaji; Kim Peerenboom; Joost van der Mullen; Gérard Degrez — `HTTP 403` — https://doi.org/10.1088/1361-6463/abd355
- **[Physics-Informed Neural Networks]** Adaptive activation functions accelerate convergence in deep and physics-informed neural networks (2019) — Ameya D. Jagtap; Kenji Kawaguchi; George Em Karniadakis — `HTTP 403` — https://doi.org/10.1016/j.jcp.2019.109136
- **[Physics-Informed Neural Networks]** Physics-informed neural networks for solving Reynolds-averaged Navier–Stokes equations (2022) — Hamidreza Eivazi; Mojtaba Tahani; Philipp Schlatter; Ricardo Vinuesa — `Invalid Content-Type: text/html` — https://doi.org/10.1063/5.0095270
- **[Physics-Informed Neural Networks]** DAS-PINNs: A deep adaptive sampling method for solving high-dimensional partial differential equations (2022) — Kejun Tang; Xiaoliang Wan; Chao Yang — `HTTP 403` — https://doi.org/10.1016/j.jcp.2022.111868
- **[Physics-Informed Neural Networks]** Physics-informed neural networks for inviscid transonic flows around an airfoil (2025) — Simon Wassing; Stefan Langer; Philipp Bekemeyer — `HTTP 403` — https://doi.org/10.1063/5.0276518
- **[Physics-Informed Neural Networks]** PINN-FORM: A new physics-informed neural network for reliability analysis with partial differential equation (2023) — Zeng Meng; Qiaochu Qian; Mengqiang Xu; Bo Yu; Ali Rıza Yıldız — `No open-access PDF / paywalled or metadata-only` — https://doi.org/10.1016/j.cma.2023.116172
- **[Physics-Informed Neural Networks]** Physics-Informed Neural Networks for Heat Transfer Problems (2021) — Shengze Cai; Zhicheng Wang; Sifan Wang; Paris G. Perdikaris; George Em Karniadakis — `No open-access PDF / paywalled or metadata-only` — https://doi.org/10.1115/1.4050542
- **[Physics-Informed Neural Networks]** A robust data-free physics-informed neural network for compressible flows with shocks (2026) — Prashant Kumar; Rajesh Ranjan — `No open-access PDF / paywalled or metadata-only` — https://doi.org/10.1016/j.compfluid.2026.106975
- **[Physics-Informed Neural Networks]** Asymptotic-preserving PINNs for relaxation systems of conservation laws: Applications to the Euler equations (2026) — Ming Kang; Xin Lei; Junfang Zhao — `No open-access PDF / paywalled or metadata-only` — https://doi.org/10.1016/j.jcp.2026.114712
- **[Rocket Nozzle PINN Hybrid]** Study on Flow and Heat Characteristics of Compressible Gas in a Supersonic Nozzle Based on PINNs with Sparse Data (2026) — Yida Shen; Bin Dong; Quan Ma; Chao Dang; Congjian Li — `Invalid Content-Type: application/octet-stream` — https://doi.org/10.32604/fhmt.2025.077096
- **[Rocket Nozzle PINN Hybrid]** AeroML: Physics-Informed Neural Networks for Aerodynamic Shape Optimization (2026) — Sajid, Hassnain; Abeeha Raza — `Invalid Content-Type: application/octet-stream, application/octet-stream` — https://doi.org/10.5281/zenodo.19536212
- **[Rocket Nozzle PINN Hybrid]** Physics-Informed Neural Networks for Inverse Problems in Supersonic Flows (2022) — Ameya D. Jagtap; Zhiping Mao; Nikolaus A. Adams; George Em Karniadakis — `HTTP 403` — https://doi.org/10.1016/j.jcp.2022.111402
- **[Rocket Nozzle PINN Hybrid]** Physics-informed neural networks for transonic flow around a cylinder with high Reynolds number (2024) — Xiang Ren; Peng Hu; Hua Su; Feizhou Zhang; Huahua Yu — `HTTP 403` — https://doi.org/10.1063/5.0200384
- **[Rocket Nozzle PINN Hybrid]** Computational design exploration of rocket nozzle using deep reinforcement learning (2025) — Aagashram Neelakandan; Arockia Selvakumar Arockia Doss; Lakshmaiya Natrayan — `HTTP 403` — https://doi.org/10.1016/j.rineng.2025.104439
- **[Rocket Nozzle PINN Hybrid]** Physics-informed neural networks for inviscid transonic flows around an airfoil (2025) — Simon Wassing; Stefan Langer; Philipp Bekemeyer — `HTTP 403` — https://doi.org/10.1063/5.0276518
- **[Rocket Nozzle PINN Hybrid]** Physics-aware recurrent convolutional neural networks for modeling multiphase compressible flows (2024) — Xinlun Cheng; Phong C. H. Nguyen; Pradeep Kumar Seshadri; Mayank Verma; Zoë J. Gray — `Invalid Content-Type: text/html` — https://doi.org/10.1016/j.ijmultiphaseflow.2024.104877
- **[Rocket Nozzle PINN Hybrid]** Leveraging Physics-Informed Neural Networks for Noise Reduction in Fluid Flow Data (2025) — Jishnu Chandran; R. Ishwariya; Chen Ji-sha; Ashish Garg; Arun Govind Neelan — `HTTP 403` — https://doi.org/10.26434/chemrxiv-2025-1qlft-v2
