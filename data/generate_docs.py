"""Deterministic generator for 100 synthetic university catalog & policy documents.

Generates:
  - 70 course syllabi (DOC-001 .. DOC-070) across 5 departments (14 each)
  - 30 academic policy memos (DOC-071 .. DOC-100)
  - eval_set.jsonl (20 labeled evaluation queries across 4 slices)

All data is strictly synthetic, deterministic (seeded), and non-commercial.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

DEPARTMENTS: dict[str, dict[str, Any]] = {
    "CS": {
        "name": "Computer Science",
        "building": "Turing Hall",
        "courses": [
            (101, "Introduction to Programming", "Python syntax, control flow, recursion, basic debugging, and unit testing"),
            (102, "Data Structures and Algorithms", "linked lists, binary search trees, hash maps, heaps, sorting, and graph traversal"),
            (201, "Computer Architecture", "instruction pipelines, cache hierarchy, virtual memory, and assembly execution"),
            (204, "Discrete Mathematics for Computing", "propositional logic, induction, graph theory, combinatorics, and modular arithmetic"),
            (210, "Database Management Systems", "relational algebra, B+ trees, ACID transactions, SQL indexing, and query optimization"),
            (301, "Operating Systems", "process scheduling, POSIX threads, mutex synchronization, deadlocks, and page replacement"),
            (305, "Computer Networks", "TCP congestion control, DNS resolution, BGP routing, TLS handshakes, and socket I/O"),
            (312, "Software Engineering", "requirements specification, modular design patterns, CI/CD pipelines, and integration testing"),
            (320, "Compiler Construction", "lexical scanning, LL/LR parsing, type checking, SSA intermediate code, and register allocation"),
            (330, "Distributed Systems", "vector clocks, Raft consensus, replication protocols, fault tolerance, and consistent hashing"),
            (401, "Machine Learning", "gradient descent, regularization, decision trees, SVMs, and cross-validation"),
            (405, "Information Retrieval", "inverted indexes, BM25 ranking, vector embeddings, hybrid fusion, and recall metrics"),
            (410, "Information Security", "symmetric encryption, public-key signatures, threat modeling, and zero-trust access control"),
            (414, "Cloud Infrastructure", "container orchestration, autoscaling policies, service meshes, and observability metrics"),
        ],
    },
    "STAT": {
        "name": "Statistics",
        "building": "Bayes Pavilion",
        "courses": [
            (101, "Foundations of Data Analysis", "descriptive statistics, box plots, sampling bias, and exploratory summaries"),
            (104, "Probability Theory I", "axioms of probability, Bayes theorem, random variables, and expectation"),
            (201, "Statistical Inference", "maximum likelihood estimation, confidence intervals, p-values, and Neyman-Pearson tests"),
            (204, "Applied Regression Modeling", "ordinary least squares, collinearity diagnostics, residual analysis, and ANOVA"),
            (215, "Experimental Design", "randomized block designs, factorial experiments, power calculations, and confounding"),
            (301, "Stochastic Processes", "Markov chains, Poisson arrivals, stationary distributions, and renewal theory"),
            (308, "Bayesian Data Analysis", "conjugate priors, posterior predictive checks, Gibbs sampling, and credible intervals"),
            (314, "Time Series Forecasting", "ARIMA models, autocorrelation, seasonal decomposition, and state-space smoothing"),
            (322, "Multivariate Statistics", "principal component analysis, canonical correlation, Mahalanobis distance, and MANOVA"),
            (330, "Nonparametric Methods", "Wilcoxon rank tests, bootstrap resampling, kernel density estimation, and splines"),
            (402, "Survival Analysis", "Kaplan-Meier curves, censoring mechanisms, log-rank tests, and Cox proportional hazards"),
            (408, "Causal Inference", "potential outcomes, directed acyclic graphs, propensity weighting, and instrumental variables"),
            (412, "High-Dimensional Statistics", "lasso shrinkage, false discovery rates, concentration inequalities, and sparse recovery"),
            (418, "Statistical Consulting Practicum", "client problem formulation, reproducible reports, ethical disclosure, and sensitivity checks"),
        ],
    },
    "MATH": {
        "name": "Mathematics",
        "building": "Euler Building",
        "courses": [
            (101, "Calculus I: Limits and Derivatives", "epsilon-delta limits, differentiation rules, related rates, and curve sketching"),
            (102, "Calculus II: Integration and Series", "definite integrals, integration by parts, Taylor polynomials, and convergence tests"),
            (201, "Linear Algebra", "Gaussian elimination, vector spaces, eigenvalues, orthogonality, and singular value decomposition"),
            (204, "Differential Equations", "first-order separable ODEs, second-order linear equations, Laplace transforms, and phase planes"),
            (212, "Multivariable Calculus", "partial derivatives, gradients, multiple integrals, divergence theorem, and Stokes theorem"),
            (301, "Real Analysis", "completeness of real numbers, metric spaces, uniform continuity, and Riemann integration"),
            (304, "Abstract Algebra", "groups, Lagrange theorem, rings, ideals, quotient structures, and finite fields"),
            (310, "Numerical Analysis", "floating-point error, Newton-Raphson root finding, LU factorization, and Runge-Kutta methods"),
            (318, "Combinatorics and Graph Theory", "generating functions, pigeonhole principle, chromatic numbers, and network flows"),
            (325, "Complex Analysis", "holomorphic functions, Cauchy integral formula, Laurent series, and residue calculus"),
            (401, "Topology", "open sets, compactness, connectedness, quotient spaces, and fundamental groups"),
            (406, "Convex Optimization", "convex sets, Lagrangian duality, KKT conditions, subgradients, and interior-point methods"),
            (411, "Partial Differential Equations", "heat equation, wave equation, Fourier separation of variables, and boundary value problems"),
            (416, "Number Theory and Cryptography", "modular congruences, Euler totient function, primality tests, and elliptic curve groups"),
        ],
    },
    "PHYS": {
        "name": "Physics",
        "building": "Faraday Center",
        "courses": [
            (101, "Classical Mechanics", "Newtonian kinematics, conservation of momentum, rotational inertia, and harmonic oscillators"),
            (105, "Electricity and Magnetism", "Coulomb law, Gauss theorem, Faraday induction, circuits, and Maxwell equations"),
            (201, "Waves and Optics", "standing waves, interference fringes, diffraction gratings, polarization, and thin lenses"),
            (208, "Thermodynamics", "laws of thermodynamics, Carnot efficiency, entropy, enthalpy, and phase diagrams"),
            (214, "Modern Physics", "special relativity, photoelectric effect, Bohr atomic spectra, and nuclear decay"),
            (301, "Quantum Mechanics I", "Schrodinger equation, potential wells, Hermitian operators, and angular momentum"),
            (306, "Classical Electrodynamics", "multipole expansions, wave guides, Poynting vectors, and relativistic electrodynamics"),
            (312, "Statistical Mechanics", "canonical ensembles, partition functions, Fermi-Dirac gases, and Bose-Einstein condensation"),
            (320, "Electronics Instrumentation", "operational amplifiers, RC filters, lock-in amplifiers, and oscilloscope measurement"),
            (328, "Computational Physics", "Monte Carlo integration, Verlet molecular dynamics, and finite-difference grids"),
            (401, "Solid State Physics", "crystal lattices, Brillouin zones, band theory, semiconductors, and superconductivity"),
            (407, "Optics and Photonics Lab", "Michelson interferometry, laser cavity alignment, fiber coupling, and spectrometer calibration"),
            (412, "Nuclear and Particle Physics", "Feynman diagrams, conservation symmetries, accelerators, and scintillation detectors"),
            (419, "Astrophysics Fundamentals", "stellar nucleosynthesis, Hertzsprung-Russell diagrams, blackbody radiation, and orbital dynamics"),
        ],
    },
    "ECON": {
        "name": "Economics",
        "building": "Marshall Hall",
        "courses": [
            (101, "Principles of Microeconomics", "supply and demand elasticity, consumer surplus, marginal cost, and market equilibrium"),
            (102, "Principles of Macroeconomics", "GDP accounting, inflation indices, unemployment dynamics, and monetary policy tools"),
            (201, "Intermediate Microeconomics", "utility maximization, Slutsky decomposition, game theory, and oligopoly competition"),
            (202, "Intermediate Macroeconomics", "IS-LM framework, Solow growth model, Phillips curve, and fiscal multipliers"),
            (210, "Econometrics I", "simple regression, Gauss-Markov assumptions, heteroskedasticity tests, and dummy variables"),
            (301, "Public Economics", "public goods, Pigouvian taxation, externalities, cost-benefit analysis, and social insurance"),
            (305, "International Trade", "comparative advantage, Heckscher-Ohlin model, tariffs, quotas, and exchange rate regimes"),
            (311, "Behavioral Economics", "prospect theory, bounded rationality, hyperbolic discounting, and choice architecture"),
            (318, "Financial Markets and Institutions", "yield curves, portfolio variance, option pricing basics, and central bank liquidity"),
            (324, "Labor Economics", "human capital investment, minimum wage effects, search frictions, and wage differentials"),
            (401, "Game Theory and Mechanism Design", "Nash equilibrium, subgame perfection, Bayesian games, and Vickrey auctions"),
            (406, "Time Series Econometrics", "unit root tests, cointegration, vector autoregressions, and Granger causality"),
            (411, "Development Economics", "microfinance incentives, agricultural productivity, education interventions, and poverty traps"),
            (415, "Industrial Organization", "price discrimination, vertical integration, antitrust screening, and platform network effects"),
        ],
    },
}

INSTRUCTORS = [
    "Dr. Ananya Rao",
    "Prof. David Chen",
    "Dr. Elena Morales",
    "Prof. Henrik Lindqvist",
    "Dr. Kavita Iyer",
    "Prof. Samuel Okafor",
    "Dr. Claire Beaumont",
    "Prof. Kenji Takahashi",
    "Dr. Nadia Mansour",
    "Prof. Thomas Gallagher",
    "Dr. Priya Nair",
    "Prof. Mateo Alvarez",
]

POLICIES: list[tuple[str, str, str, str]] = [
    (
        "POL-01",
        "Final Examination Deferral and Medical Excuse",
        "Office of Academic Registry",
        (
            "Students unable to attend a scheduled final examination due to sudden illness or family bereavement "
            "must file Form EX-104 within 48 hours of the missed examination window. Supporting documentation from "
            "a licensed physician or university health clinic must specify the exact dates of incapacitation. "
            "Approved deferrals are scheduled during the supplementary examination week in January or June. "
            "An unexcused absence without documentation results in a score of zero for the final assessment component."
        ),
    ),
    (
        "POL-02",
        "Academic Integrity and Plagiarism Sanctions",
        "Academic Conduct Committee",
        (
            "All submitted assignments, laboratory reports, and codebases must reflect original student work unless "
            "group collaboration is explicitly permitted in the syllabus. Unattributed copying, unauthorized sharing "
            "of solution repositories, or fabricating experimental measurements constitutes a Category I violation. "
            "A first confirmed offense results in a zero grade on the assignment plus a formal transcript notation "
            "held internally for two semesters; a second offense triggers mandatory one-semester suspension."
        ),
    ),
    (
        "POL-03",
        "Late Coursework Submission Penalty Schedule",
        "Undergraduate Studies Board",
        (
            "Unless an instructor specifies stricter deadlines in the course syllabus, late submissions of essays, "
            "problem sets, and programming assignments incur a deduction of 10 percent of total possible marks per "
            "24-hour period past the portal timestamp. Submissions more than 72 hours late receive automatic zero "
            "credit so solution keys can be released promptly to the cohort. Each student receives two 24-hour "
            "penalty-free grace tokens per semester via the student portal prior to the original due date."
        ),
    ),
    (
        "POL-04",
        "Course Add, Drop, and Late Withdrawal Deadlines",
        "Office of Academic Registry",
        (
            "Students may add or drop courses without transcript record through Friday of Week 2 of the semester. "
            "Between Week 3 and Week 8, dropping a course requires advisor electronic sign-off and records a neutral "
            "'W' grade that does not affect cumulative GPA. Withdrawals after Week 8 are granted solely for verified "
            "medical or compassionate hardship upon petition to the Faculty Dean; failing coursework alone is not "
            "sufficient grounds for a late retroactive withdrawal."
        ),
    ),
    (
        "POL-05",
        "Grade Appeal and Script Re-Evaluation Window",
        "Office of Academic Registry",
        (
            "A student who believes an arithmetic error or rubric misapplication occurred in final grading must first "
            "contact the course instructor in writing within 10 business days of official grade publication. If the "
            "informal review does not resolve the discrepancy, a formal Grade Appeal Petition carrying a refundable "
            "$25 administrative review fee may be submitted to the Department Chair within 15 business days. "
            "Re-evaluation may raise, affirm, or lower the assigned grade if scoring errors favored the student."
        ),
    ),
    (
        "POL-06",
        "Semester Credit Overload Approval Criteria",
        "Undergraduate Studies Board",
        (
            "Standard full-time undergraduate enrollment ranges between 12 and 18 credit hours per regular semester. "
            "Students seeking an overload of 19 to 22 credits must hold a minimum cumulative GPA of 3.40 across at "
            "least 24 completed graded credits and have zero unresolved Incomplete ('I') grades. Overload petitions "
            "above 22 credits require written endorsement from both the faculty advisor and the Associate Dean prior "
            "to the end of the Week 1 registration window."
        ),
    ),
    (
        "POL-07",
        "Laboratory Safety and Personal Protective Equipment",
        "Environmental Health and Safety Office",
        (
            "Entry into wet chemistry, optics, or high-voltage instructional laboratories requires completion of the "
            "annual online Safety Module LAB-100 with a score of 90 percent or higher. Closed-toe shoes, ANSI Z87.1 "
            "splash goggles, and buttoned flame-resistant coats are mandatory whenever benches are active; food and "
            "open beverage containers are strictly prohibited inside lab rooms. Instructors hold authority to dismiss "
            "any participant committing repeated safety breaches for the remainder of the lab session."
        ),
    ),
    (
        "POL-08",
        "Senior Thesis Defense and Formatting Standards",
        "Honors Thesis Council",
        (
            "Candidates completing a senior honors thesis must submit a bound PDF manuscript following the 12-point "
            "single-column archive template at least 14 calendar days prior to the oral defense date. Defense panels "
            "consist of the primary supervisor plus two faculty examiners, including at least one member from outside "
            "the student's immediate research group. Final library deposit requires signed approval of all requested "
            "textual corrections no later than the final Wednesday of the exam period."
        ),
    ),
    (
        "POL-09",
        "Cross-Department Elective Credit Limits",
        "Curriculum Planning Committee",
        (
            "Degree candidates may count up to 12 credit hours of upper-division 300-level or 400-level coursework "
            "from outside their primary department toward technical elective requirements, provided prerequisites are "
            "satisfied. Introductory 100-level survey courses from external departments fulfill breadth requirements "
            "only and cannot replace major core credits. Pre-approval via Form CUR-22 ensures external electives map "
            "cleanly in the graduation audit system."
        ),
    ),
    (
        "POL-10",
        "Course Waitlist Priority and Prerequisite Overrides",
        "Office of Academic Registry",
        (
            "Automated waitlists promote students strictly by registration queue order until 5:00 PM on Day 5 of the "
            "semester, prioritizing graduating seniors who require the course for degree completion. Automated holds "
            "block enrollment if prerequisite minimum grades (typically C or higher) are missing from the transcript. "
            "Prerequisite override codes may be issued solely by the course instructor based on verified equivalent "
            "transfer coursework or placement examination results."
        ),
    ),
    (
        "POL-11",
        "Dean's List Honor Roll Eligibility",
        "Office of the Provost",
        (
            "Full-time students completing at least 14 graded credit hours in a single Fall or Spring term with a term "
            "GPA of 3.75 or higher and no grade below B-minus are placed on the semester Dean's List. Courses taken "
            "on a Pass/Fail basis do not count toward the 14-credit minimum threshold. The distinction is recorded on "
            "the official academic transcript within three weeks after final grade certification."
        ),
    ),
    (
        "POL-12",
        "Incomplete ('I') Grade Conversion Deadline",
        "Office of Academic Registry",
        (
            "A temporary Incomplete ('I') grade may be granted only when a student has completed at least 70 percent "
            "of coursework at a passing standard but faces a documented emergency during the final two weeks of term. "
            "The instructor and student must sign an Incomplete Completion Contract specifying exact deliverables and "
            "deadlines. Unresolved 'I' grades automatically convert to 'F' after 60 calendar days into the next "
            "regular Fall or Spring semester unless an extension is authorized by the Dean."
        ),
    ),
    (
        "POL-13",
        "Pass/Fail Grading Election Limits",
        "Undergraduate Studies Board",
        (
            "Sophomore, junior, and senior students in good academic standing may elect Pass/Fail grading for at most "
            "one free-elective course per semester, capped at 12 Pass/Fail credits over an entire four-year degree. "
            "Major core requirements, prerequisites for subsequent required courses, and honors seminars are ineligible "
            "for Pass/Fail conversion. A Pass ('P') requires earning an equivalent grade of C-minus or higher."
        ),
    ),
    (
        "POL-14",
        "Transfer Credit Evaluation and Residency Cap",
        "Admissions and Credit Transfer Office",
        (
            "Accredited external university courses with a verified grade of B-minus (2.70) or higher may transfer "
            "up to a maximum of 60 semester credits toward a 120-credit bachelor's degree. At least 45 of the final "
            "60 degree credits, including half of all upper-division major coursework, must be completed in residence "
            "at the home institution. Transfer grades appear as 'TR' and do not enter the institutional GPA calculation."
        ),
    ),
    (
        "POL-15",
        "Summer Intensive Term Enrollment Cap",
        "Summer Session Administration",
        (
            "Because summer intensive courses compress 15 weeks of instruction into 6 weeks, students are restricted "
            "to a maximum of 8 credit hours per summer sub-term or 12 credits across the entire summer session. "
            "Laboratory sciences carrying heavy weekly bench hours may be paired with only one additional lecture "
            "course. Withdrawals during summer sessions follow an accelerated 5-business-day penalty-free drop window."
        ),
    ),
    (
        "POL-16",
        "Disability and Extended-Time Exam Accommodations",
        "Student Accessibility Center",
        (
            "Students holding documented learning, sensory, or physical accommodation plans receive adjusted testing "
            "conditions such as 1.5x or 2.0x exam duration, distraction-reduced rooms, or screen-reader formats. "
            "Accommodation letters must be activated through the Accessibility Portal at least 7 business days before "
            "any scheduled midterm or final assessment. Instructors coordinate directly with the Center's proctoring "
            "desk to guarantee identical question sheets and secure test delivery."
        ),
    ),
    (
        "POL-17",
        "Exam Room Conduct and Authorized Calculator Rules",
        "Examinations Office",
        (
            "Smartwatches, wireless earbuds, and internet-connected devices must remain powered off and stowed inside "
            "sealed bags beneath desks throughout all closed-book examinations. Unless a syllabus explicitly allows "
            "programmable or graphing devices, only non-programmable scientific calculators approved under List CAL-02 "
            "may sit on examination desks. Proctors inspect device covers at entry and confiscate unauthorized notes "
            "for immediate Academic Conduct review."
        ),
    ),
    (
        "POL-18",
        "Teaching Assistant Office Hours and Grading Boundaries",
        "Faculty Pedagogy Council",
        (
            "Graduate and undergraduate Teaching Assistants must hold at least 2 scheduled in-person or virtual drop-in "
            "office hours per week during active instruction. While TAs may assist with debugging concepts and rubric "
            "clarifications, they are prohibited from completing graded homework lines or altering official course "
            "grades without written instructor co-sign. Any potential personal relationship with an enrolled student "
            "must be disclosed immediately to avoid conflict of interest in grading."
        ),
    ),
    (
        "POL-19",
        "Undergraduate Research Ethics and IRB Review",
        "Institutional Review Board",
        (
            "Any senior project, capstone study, or independent research collecting survey data, interviews, or "
            "behavioral logs from human participants requires prior clearance from the Institutional Review Board "
            "before data collection begins. Exemption screening Form IRB-01 typically completes within 7 business days "
            "for anonymous minimal-risk educational surveys. Collecting identifiable participant data without approved "
            "consent scripts invalidates the dataset for publication or thesis submission."
        ),
    ),
    (
        "POL-20",
        "Varsity Athletics and Official Representation Waivers",
        "Office of Student Affairs",
        (
            "Student-athletes traveling for sanctioned intercollegiate tournaments receive excused absence coverage "
            "upon presenting official roster travel letters signed by the Athletics Director at least 10 days before "
            "departure. Excused absences permit rescheduling quizzes and midterms without grade penalty, though students "
            "remain responsible for mastering missed lecture material and submitting asynchronous online assignments "
            "on schedule unless travel blocks network access."
        ),
    ),
    (
        "POL-21",
        "Course Auditing Registration and Participation Rules",
        "Office of Academic Registry",
        (
            "Enrolled degree students in good standing may audit one lecture course per term with instructor signature, "
            "receiving an 'AU' transcript notation carrying zero credit hours and zero GPA weight. Auditors attend "
            "lectures and receive syllabus readings, but instructors are not obligated to grade exams or problem sets "
            "for auditing participants. Laboratory and studio courses with limited bench seats are closed to auditing."
        ),
    ),
    (
        "POL-22",
        "Capstone Team Composition and Peer Evaluation Policy",
        "Undergraduate Studies Board",
        (
            "Senior capstone projects require teams of 3 to 5 students unless an individual research exemption is "
            "approved prior to Week 3. Each milestone carries both a shared deliverable grade (70 percent) and an "
            "individual contribution score (30 percent) calibrated through Git commit audits, lab notebooks, and "
            "confidential peer reviews. Persistent non-participation documented over two consecutive sprint reviews "
            "allows the instructor to separate a member onto an individual remediation track."
        ),
    ),
    (
        "POL-23",
        "Supplementary Re-Sit Examination Eligibility",
        "Examinations Office",
        (
            "Graduating final-year students who fail a single required course with a numeric score between 40 and 49 "
            "percent (just below the 50 percent pass floor) qualify for one supplementary re-sit examination prior to "
            "degree conferral. The maximum recorded course grade following a passed re-sit exam is capped at 'C' "
            "(2.00 GPA points), and lab/project marks carry over unchanged. Students scoring below 40 percent must "
            "retake the full course in a subsequent term."
        ),
    ),
    (
        "POL-24",
        "Latin Graduation Honors GPA Thresholds",
        "Office of the Provost",
        (
            "Baccalaureate degrees are awarded with Latin honors based strictly on cumulative institutional GPA across "
            "at least 60 graded residential credits: Cum Laude requires 3.55 to 3.74, Magna Cum Laude requires 3.75 to "
            "3.89, and Summa Cum Laude requires 3.90 or higher alongside zero academic integrity sanctions on record. "
            "Rounding of GPAs (for example, 3.896 to 3.90) is strictly prohibited during honors certification."
        ),
    ),
    (
        "POL-25",
        "Independent Study Course Registration Rules",
        "Curriculum Planning Committee",
        (
            "Upper-division students with a cumulative GPA of 3.00 or above may enroll in 1 to 3 credits of guided "
            "Independent Study (numbered 499) under a consenting full-time faculty supervisor. Before Week 2 ends, "
            "the student must upload a two-page proposal specifying weekly reading milestones, evaluation artifacts, "
            "and meeting cadence. At most 6 credits of 499 Independent Study may apply toward graduation requirements."
        ),
    ),
    (
        "POL-26",
        "Compute Cluster Quotas and Academic Software Licensing",
        "Research Computing Services",
        (
            "Students enrolled in 300-level and 400-level quantitative courses receive a baseline allocation of 50 GB "
            "network home storage and 40 GPU-hours per month on the instructional Slurm cluster. Academic software "
            "licenses provisioned via campus SSO automatically deactivate 30 days after graduation or withdrawal. "
            "Mining cryptocurrency or hosting external public web services on university compute nodes results in "
            "immediate account suspension."
        ),
    ),
    (
        "POL-27",
        "Academic Field Trip Liability and Consent Waivers",
        "Office of Student Affairs",
        (
            "Mandatory off-campus field surveys, museum visits, or observatory trips require every participant to file "
            "the signed Risk Acknowledgment Form SAF-19 at least 72 hours prior to bus departure. Students unable to "
            "travel due to medical or visa constraints must be provided an equivalent campus-based analytical assignment "
            "without grading disadvantage. University insurance covers authorized group transport only; private "
            "vehicles are discouraged."
        ),
    ),
    (
        "POL-28",
        "Early Final Exam Rescheduling for Exam Conflicts",
        "Examinations Office",
        (
            "A student scheduled for three or more final examinations within any consecutive 24-hour window, or two "
            "examinations scheduled simultaneously, is entitled to reschedule the middle or lower-enrollment exam. "
            "Conflict relief requests must be submitted through the Exam Portal at least 21 calendar days prior to the "
            "start of final exam week. Travel bookings or early vacation flights do not qualify as valid conflict "
            "grounds for early examination."
        ),
    ),
    (
        "POL-29",
        "Transcript Holds and Overdue Library Equipment Rules",
        "Student Financial and Library Services",
        (
            "Official transcript issuance and next-term course registration are automatically placed on administrative "
            "hold if overdue balances exceed $100 or loaned laboratory/library equipment remains unreturned past 14 "
            "days beyond its due date. Holds clear automatically within 2 business hours of online balance settlement "
            "or physical return verification at the Main Desk. Graduating diplomas are held until all departmental "
            "keycard and locker returns are cleared."
        ),
    ),
    (
        "POL-30",
        "Academic Probation and Dismissal Recovery Protocol",
        "Academic Standing Committee",
        (
            "Any degree student whose semester or cumulative GPA falls below 2.00 is placed on Academic Probation for "
            "the following regular term and restricted to a maximum course load of 13 credits alongside mandatory "
            "biweekly advising check-ins. Raising cumulative GPA back to 2.00 or higher restores Good Standing; two "
            "consecutive terms on probation with term GPA below 2.00 trigger academic suspension unless an appeal "
            "demonstrating structural recovery is approved."
        ),
    ),
]

EVAL_QUESTIONS: list[dict[str, Any]] = [
    # --- Slice 1: exact_lookup (course codes / policy IDs) ---
    {
        "id": "Q-01",
        "slice": "exact_lookup",
        "question": "What are the prerequisites, credits, and pass threshold for CS-301 Operating Systems?",
        "expected_answerable": True,
        "expected_doc_ids": ["DOC-006"],
        "expected_keywords": ["CS-301", "CS-201"],
    },
    {
        "id": "Q-02",
        "slice": "exact_lookup",
        "question": "Under POL-03, what is the late submission penalty per 24 hours and after how many hours is zero credit given?",
        "expected_answerable": True,
        "expected_doc_ids": ["DOC-073"],
        "expected_keywords": ["10 percent", "72 hours"],
    },
    {
        "id": "Q-03",
        "slice": "exact_lookup",
        "question": "Which building hosts STAT-308 Bayesian Data Analysis and what topics does it cover?",
        "expected_answerable": True,
        "expected_doc_ids": ["DOC-021"],
        "expected_keywords": ["Bayes Pavilion", "Gibbs sampling"],
    },
    {
        "id": "Q-04",
        "slice": "exact_lookup",
        "question": "What score is required on Safety Module LAB-100 in POL-07 to enter instructional laboratories?",
        "expected_answerable": True,
        "expected_doc_ids": ["DOC-077"],
        "expected_keywords": ["90 percent", "LAB-100"],
    },
    {
        "id": "Q-05",
        "slice": "exact_lookup",
        "question": "What prerequisites are listed for ECON-401 Game Theory and Mechanism Design?",
        "expected_answerable": True,
        "expected_doc_ids": ["DOC-067"],
        "expected_keywords": ["ECON-102", "ECON-311"],
    },
    # --- Slice 2: semantic (natural-language queries without policy IDs) ---
    {
        "id": "Q-06",
        "slice": "semantic",
        "question": "What form and deadline apply if a student misses a final exam because of sudden illness?",
        "expected_answerable": True,
        "expected_doc_ids": ["DOC-071"],
        "expected_keywords": ["EX-104", "48 hours"],
    },
    {
        "id": "Q-07",
        "slice": "semantic",
        "question": "What minimum GPA is required to graduate Summa Cum Laude and is rounding allowed?",
        "expected_answerable": True,
        "expected_doc_ids": ["DOC-094"],
        "expected_keywords": ["3.90", "prohibited"],
    },
    {
        "id": "Q-08",
        "slice": "semantic",
        "question": "How long does a student have to resolve an Incomplete I grade before it turns into an F?",
        "expected_answerable": True,
        "expected_doc_ids": ["DOC-082"],
        "expected_keywords": ["60 calendar days", "70 percent"],
    },
    {
        "id": "Q-09",
        "slice": "semantic",
        "question": "When can a student ask to reschedule a final examination due to having three exams back to back?",
        "expected_answerable": True,
        "expected_doc_ids": ["DOC-098"],
        "expected_keywords": ["24-hour", "21 calendar days"],
    },
    {
        "id": "Q-10",
        "slice": "semantic",
        "question": "What happens if a student's GPA drops below 2.00 for two terms in a row?",
        "expected_answerable": True,
        "expected_doc_ids": ["DOC-100"],
        "expected_keywords": ["13 credits", "suspension"],
    },
    # --- Slice 3: unsupported_in_domain (plausible catalog traps NOT in the 100 docs) ---
    {
        "id": "Q-11",
        "slice": "unsupported_in_domain",
        "question": "What are the prerequisites and lab room for BIO-499 Synthetic Virology?",
        "expected_answerable": False,
        "expected_doc_ids": [],
        "expected_keywords": [],
    },
    {
        "id": "Q-12",
        "slice": "unsupported_in_domain",
        "question": "According to POL-99, how are tuition refunds processed in cryptocurrency?",
        "expected_answerable": False,
        "expected_doc_ids": [],
        "expected_keywords": [],
    },
    {
        "id": "Q-13",
        "slice": "unsupported_in_domain",
        "question": "Does ARCH-210 Urban Studio Design require a physical portfolio submission?",
        "expected_answerable": False,
        "expected_doc_ids": [],
        "expected_keywords": [],
    },
    {
        "id": "Q-14",
        "slice": "unsupported_in_domain",
        "question": "What is the minimum TOEFL score for international PhD admissions?",
        "expected_answerable": False,
        "expected_doc_ids": [],
        "expected_keywords": [],
    },
    {
        "id": "Q-15",
        "slice": "unsupported_in_domain",
        "question": "Who teaches CHEM-315 Organic Spectroscopy and what textbook does it use?",
        "expected_answerable": False,
        "expected_doc_ids": [],
        "expected_keywords": [],
    },
    # --- Slice 4: unsupported_out_of_domain (completely outside academic catalog/rules) ---
    {
        "id": "Q-16",
        "slice": "unsupported_out_of_domain",
        "question": "What is the Sunday evening shuttle bus schedule for the North Residence Loop?",
        "expected_answerable": False,
        "expected_doc_ids": [],
        "expected_keywords": [],
    },
    {
        "id": "Q-17",
        "slice": "unsupported_out_of_domain",
        "question": "How much does the unlimited campus dining meal plan cost per semester?",
        "expected_answerable": False,
        "expected_doc_ids": [],
        "expected_keywords": [],
    },
    {
        "id": "Q-18",
        "slice": "unsupported_out_of_domain",
        "question": "Which country won the 2022 FIFA World Cup final?",
        "expected_answerable": False,
        "expected_doc_ids": [],
        "expected_keywords": [],
    },
    {
        "id": "Q-19",
        "slice": "unsupported_out_of_domain",
        "question": "What are the visitor parking hourly rates at the downtown medical center?",
        "expected_answerable": False,
        "expected_doc_ids": [],
        "expected_keywords": [],
    },
    {
        "id": "Q-20",
        "slice": "unsupported_out_of_domain",
        "question": "How do I reset the Wi-Fi password on my home router?",
        "expected_answerable": False,
        "expected_doc_ids": [],
        "expected_keywords": [],
    },
]


def _pick_prerequisite(dept: str, index_in_dept: int, courses: list[tuple[int, str, str]]) -> str:
    """Assign deterministic, realistic prerequisites based on course index."""
    if index_in_dept < 2:
        return "None (open to incoming first-year students)"
    if index_in_dept < 5:
        prev_num, prev_title, _ = courses[index_in_dept - 2]
        return f"{dept}-{prev_num} ({prev_title}) with grade C or higher"
    prev_num, prev_title, _ = courses[index_in_dept - 3]
    base_num, _, _ = courses[1]
    return f"{dept}-{base_num} and {dept}-{prev_num} ({prev_title}) with grade C or higher"


def _build_course_doc(
    doc_num: int,
    dept: str,
    dept_info: dict[str, Any],
    idx: int,
    course: tuple[int, str, str],
    courses: list[tuple[int, str, str]],
    rng: random.Random,
) -> dict[str, Any]:
    """Build one synthetic course syllabus document."""
    doc_id = f"DOC-{doc_num:03d}"
    course_num, title, topics = course
    course_code = f"{dept}-{course_num}"
    credits = 4 if course_num >= 300 and idx % 2 == 0 else 3
    instructor = INSTRUCTORS[(doc_num + idx) % len(INSTRUCTORS)]
    room = f"{dept_info['building']} Room {100 + ((doc_num * 7) % 320)}"
    prereq = _pick_prerequisite(dept, idx, courses)

    # Distinct grading breakdown per course so evaluations remain unambiguous.
    midterm_pct = rng.choice([25, 30])
    final_pct = rng.choice([35, 40])
    coursework_pct = 100 - midterm_pct - final_pct
    pass_threshold = 50 if course_num < 300 else 55
    office_day = rng.choice(["Monday & Wednesday", "Tuesday & Thursday"])
    office_slot = rng.choice(["10:00-11:30", "14:00-15:30", "16:00-17:30"])
    attendance_floor = 75 if course_num < 300 else 80

    content = (
        f"Document ID: {doc_id}\n"
        f"Category: Course Syllabus\n"
        f"Course Code: {course_code}\n"
        f"Course Title: {title}\n"
        f"Department: {dept_info['name']} ({dept})\n"
        f"Credit Hours: {credits}\n"
        f"Instructor: {instructor}\n"
        f"Location: {room}\n"
        f"Office Hours: {office_day} {office_slot}\n"
        f"Prerequisites: {prereq}\n\n"
        f"Course Overview:\n"
        f"{course_code} ({title}) is a {credits}-credit {dept_info['name']} course offered in "
        f"{dept_info['building']}. Lectures and guided problem sessions systematically cover {topics}. "
        f"Students apply theoretical concepts through weekly structured exercises, analytical write-ups, "
        f"and hands-on module assessments designed to build independent problem-solving fluency.\n\n"
        f"Assessment and Grading Scheme:\n"
        f"Final grades in {course_code} combine continuous coursework ({coursework_pct}%), a closed-book "
        f"midterm examination ({midterm_pct}%), and a comprehensive final examination ({final_pct}%). "
        f"To pass {course_code}, students must earn at least {pass_threshold}% overall and achieve a minimum "
        f"of 40% on the final examination component. Laboratory or recitation attendance below {attendance_floor}% "
        f"forfeits eligibility for bonus participation points unless covered by an approved medical excuse.\n\n"
        f"Course Logistics:\n"
        f"Weekly problem sets are due Fridays at 23:59 via the campus course portal. All academic conduct, "
        f"late penalty, and examination deferral requests in {course_code} follow institutional policies POL-01 "
        f"through POL-05 unless stricter milestone cutoffs are announced in Week 1."
    )

    return {
        "doc_id": doc_id,
        "doc_type": "course_syllabus",
        "title": f"{course_code}: {title}",
        "department": dept,
        "course_code": course_code,
        "content": content,
    }


def _build_policy_doc(doc_num: int, policy: tuple[str, str, str, str]) -> dict[str, Any]:
    """Build one synthetic academic policy document."""
    doc_id = f"DOC-{doc_num:03d}"
    policy_id, title, owner, body = policy

    content = (
        f"Document ID: {doc_id}\n"
        f"Category: Academic Regulation Memo\n"
        f"Policy ID: {policy_id}\n"
        f"Policy Title: {title}\n"
        f"Issuing Authority: {owner}\n"
        f"Effective Term: Academic Year 2026-2027\n\n"
        f"Policy Rule Summary:\n"
        f"{body}\n\n"
        f"Compliance and Records:\n"
        f"All inquiries referencing {policy_id} ({title}) should include the student's university ID number "
        f"and relevant semester code when submitted to the {owner}. Official records and exceptions under "
        f"{policy_id} are logged digitally in the student administration ledger for audit verification."
    )

    return {
        "doc_id": doc_id,
        "doc_type": "academic_policy",
        "title": f"{policy_id}: {title}",
        "department": "ADMIN",
        "policy_id": policy_id,
        "content": content,
    }


def generate_corpus(output_dir: Path, eval_path: Path, seed: int = 42) -> list[dict[str, Any]]:
    """Generate 100 synthetic documents, manifest.json, and eval_set.jsonl."""
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    eval_path.parent.mkdir(parents=True, exist_ok=True)

    docs: list[dict[str, Any]] = []
    doc_num = 1

    # 1. Generate 70 course syllabi (14 per department * 5 departments)
    for dept, dept_info in DEPARTMENTS.items():
        courses = dept_info["courses"]
        for idx, course in enumerate(courses):
            doc = _build_course_doc(doc_num, dept, dept_info, idx, course, courses, rng)
            docs.append(doc)
            doc_num += 1

    # 2. Generate 30 academic policy memos
    for policy in POLICIES:
        doc = _build_policy_doc(doc_num, policy)
        docs.append(doc)
        doc_num += 1

    assert len(docs) == 100, f"Expected 100 docs, got {len(docs)}"

    # Write individual .txt documents plus a clean manifest for easy inspection.
    manifest_records: list[dict[str, Any]] = []
    for doc in docs:
        file_path = output_dir / f"{doc['doc_id']}.txt"
        file_path.write_text(doc["content"], encoding="utf-8")
        manifest_records.append(
            {
                "doc_id": doc["doc_id"],
                "doc_type": doc["doc_type"],
                "title": doc["title"],
                "department": doc["department"],
                "file_name": file_path.name,
            }
        )

    (output_dir / "manifest.json").write_text(
        json.dumps(manifest_records, indent=2),
        encoding="utf-8",
    )

    with eval_path.open("w", encoding="utf-8") as fh:
        for item in EVAL_QUESTIONS:
            fh.write(json.dumps(item) + "\n")

    return docs


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 100 synthetic university RAG documents.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "corpus",
        help="Directory to write DOC-001.txt .. DOC-100.txt",
    )
    parser.add_argument(
        "--eval-path",
        type=Path,
        default=Path(__file__).resolve().parent / "eval_set.jsonl",
        help="Output path for the synthetic evaluation Q&A JSONL file",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic generation")
    args = parser.parse_args()

    docs = generate_corpus(args.output_dir, args.eval_path, seed=args.seed)
    print(f"Generated {len(docs)} documents in {args.output_dir}")
    print(f"Generated {len(EVAL_QUESTIONS)} eval questions in {args.eval_path}")


if __name__ == "__main__":
    main()
