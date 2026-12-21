"""
Generator script for authentic academic evaluation PDFs:
1. Cybersecurity: Continuous Ephemeral Attestation for Microservice Service Meshes
2. Computational Biology: Kinetic Modeling of CRISPR-Cas9 Off-Target Binding via High-Throughput Guide-Seq
"""

import fitz

def create_cybersecurity_pdf(filepath: str):
    doc = fitz.open()
    
    # Page 1: Title, Authors, Abstract, Introduction, Threat Model
    p1 = doc.new_page(width=612, height=792) # Standard Letter size
    
    # Spanning Header
    header_text = (
        "Continuous Ephemeral Attestation for Microservice Service Meshes\n\n"
        "Alicia Hernandez, Marcus Vance, Kenji Sato\n"
        "Department of Cybersecurity and Systems, Pacific Institute of Technology\n\n"
        "Abstract\n"
        "Modern cloud-native environments rely heavily on mutual TLS (mTLS) for microservice identities. "
        "However, static cryptographic certificates fail to protect against runtime memory compromise, "
        "enclave escape, or insider key exfiltration. In this paper, we propose Continuous Ephemeral "
        "Attestation Protocol (CEAP), a hardware-grounded security mechanism that continuously validates "
        "enclave integrity measurements across high-throughput distributed service meshes. CEAP pairs "
        "ephemeral rotating micro-credentials with trusted execution environments (TEEs) to restrict token "
        "validity windows to under 500 milliseconds without incurring prohibitive latency."
    )
    p1.insert_textbox(fitz.Rect(54, 50, 558, 220), header_text, fontsize=9.5)
    
    # Left Column: Section 1 Introduction
    col1_text = (
        "1. Introduction\n\n"
        "Distributed service meshes deploy sidecar proxies such as Envoy to mediate inter-service communication. "
        "While perimeter security is commonly deprecated in favor of Zero-Trust Network Architecture (ZTNA), existing "
        "implementations still distribute long-lived X.509 leaf certificates with validity durations spanning hours or "
        "days. If an adversary achieves remote code execution within a microservice container, exfiltrated certificates "
        "allow lateral movement across internal clusters.\n\n"
        "To mitigate this vulnerability, continuous runtime verification is mandatory. Previous remote attestation "
        "schemes relying on centralized certificate authorities introduce latency bottlenecks exceeding 80ms per RPC. "
        "CEAP addresses this tradeoff by decoupling root enclave attestation from decentralized ephemeral token "
        "verification."
    )
    p1.insert_textbox(fitz.Rect(54, 230, 290, 720), col1_text, fontsize=9.5)
    
    # Right Column: Section 2 Threat Model & Trust Assumptions
    col2_text = (
        "2. Threat Model & Trust Assumptions\n\n"
        "We consider an active network adversary who can inspect and inject arbitrary packets across service mesh links. "
        "Furthermore, we assume a compromised host operating system where an attacker possesses root privileges on the "
        "hypervisor or container runtime. The attacker may attempt transient execution attacks or memory scraping of "
        "neighboring containers.\n\n"
        "Our trust foundation is anchored strictly in Trusted Execution Environments (specifically AMD SEV-SNP and "
        "Intel SGX). We assume cryptographic primitives including Ed25519 signatures and SHA-256 hash digests remain "
        "computationally intractable. Denial-of-service (DoS) attacks on network infrastructure are considered out of scope."
    )
    p1.insert_textbox(fitz.Rect(322, 230, 558, 720), col2_text, fontsize=9.5)
    
    # Page 2: Section 3 CEAP Protocol & Architecture
    p2 = doc.new_page(width=612, height=792)
    p2_col1 = (
        "3. Methodology: Continuous Ephemeral Attestation Protocol (CEAP)\n\n"
        "CEAP operates through three synchronized architectural layers:\n\n"
        "1. Hardware Enclave Measurement: When a microservice pod initializes, the secure processor computes a launch "
        "measurement digest representing container binary code and initial state. This measurement is cryptographically "
        "signed by the platform hardware manufacturer root key.\n\n"
        "2. Ephemeral Token Derivation: Instead of transmitting raw quote reports across every RPC request, the local "
        "node agent derives an Ephemeral Verification Key (EVK). The EVK expires after 500 milliseconds and is tied "
        "directly to monotonic counter ticks.\n\n"
        "3. Decentralized Sidecar Validation: Receiving Envoy sidecars verify the EVK signature locally against a cached "
        "attestation bitmap without dispatching external network roundtrips to an identity authority."
    )
    p2.insert_textbox(fitz.Rect(54, 50, 290, 720), p2_col1, fontsize=9.5)
    
    p2_col2 = (
        "3.1 Cryptographic Key Rotation Scheme\n\n"
        "Key rotation in CEAP employs a dual-stage ratchet mechanism. Every 250 milliseconds, the client enclave advances "
        "its forward-secure key state using HKDF-Expand with context-specific salt. When a mesh peer receives a connection "
        "request, it validates that the ratchet index matches the expected temporal drift window.\n\n"
        "3.2 Zero-Trust Policy Enforcement\n\n"
        "In addition to cryptographic identity, CEAP evaluates service mesh role-based access policies (RBAC). Access "
        "decisions verify both the valid hardware measurement digest and caller service claims before decrypting RPC payloads."
    )
    p2.insert_textbox(fitz.Rect(322, 50, 558, 720), p2_col2, fontsize=9.5)
    
    # Page 3: Evaluation & Documented Limitations
    p3 = doc.new_page(width=612, height=792)
    p3_col1 = (
        "4. Empirical Evaluation\n\n"
        "We evaluated CEAP on an experimental Kubernetes cluster comprising 64 AMD EPYC 7763 nodes running 500 microservice "
        "pods under synthetic gRPC workloads. Compared against standard SPIFFE/SPIRE mTLS implementations, CEAP achieved "
        "a 94.2% reduction in token validity exposure window.\n\n"
        "Under sustained throughput of 45,000 requests per second, the mean latency overhead introduced by CEAP was "
        "measured at 0.38 milliseconds per RPC, compared to 0.22 milliseconds for baseline mTLS. Peak memory consumption "
        "of the node attestation daemon stabilized at 42 MB per worker node."
    )
    p3.insert_textbox(fitz.Rect(54, 50, 290, 400), p3_col1, fontsize=9.5)
    
    p3_lim = (
        "5. Documented Limitations & Vulnerabilities\n\n"
        "Our empirical analysis revealed three distinct operational limitations:\n\n"
        "- Clock Skew Sensitivity: CEAP requires peer nodes to maintain temporal synchronization within 50 milliseconds. "
        "In multi-region clouds with severe Network Time Protocol (NTP) drift, false attestation rejections occurred in 1.4% of handshakes.\n\n"
        "- Side-Channel Cache Contention: Under extreme CPU load, microarchitectural L3 cache contention within shared TEE "
        "cores induced jitter during EVK derivation, increasing tail latency (p99) to 4.2 milliseconds.\n\n"
        "- Cold-Start Latency: Initial hardware enclave quote generation requires 180 milliseconds during container cold "
        "starts, delaying immediate pod readiness in aggressive auto-scaling bursts."
    )
    p3.insert_textbox(fitz.Rect(54, 420, 558, 720), p3_lim, fontsize=9.5)
    
    doc.save(filepath)
    doc.close()
    print(f"Saved {filepath}")


def create_genomics_pdf(filepath: str):
    doc = fitz.open()
    
    # Page 1: Title, Authors, Abstract, Introduction
    p1 = doc.new_page(width=612, height=792)
    
    header_text = (
        "Kinetic Modeling of CRISPR-Cas9 Off-Target Binding via High-Throughput Guide-Seq\n\n"
        "Beatrice Zhao, Liam O'Connor, Aris Thorne\n"
        "Center for Genome Engineering, Institute for Genomic Medicine\n\n"
        "Abstract\n"
        "Therapeutic gene editing using Streptococcus pyogenes Cas9 (SpCas9) is often constrained by unintentional "
        "cleavage at genomic off-target sites that share partial sequence homology with the single guide RNA (sgRNA). "
        "Existing machine learning scoring tools rely heavily on static position-weight matrices and fail to capture "
        "the time-dependent thermodynamics of R-loop propagation. In this study, we introduce CasKin, a biophysical "
        "kinetic model that predicts off-target binding and cleavage rates based on explicit guide-target unwinding "
        "free energy landscapes. Validated on Guide-Seq datasets across human HEK293 cell lines, CasKin achieves an "
        "AUROC of 0.941 in distinguishing verified off-target sites."
    )
    p1.insert_textbox(fitz.Rect(54, 40, 558, 220), header_text, fontsize=9.0)
    
    col1_text = (
        "1. Introduction\n\n"
        "CRISPR-Cas9 operates by assembling a ribonucleoprotein (RNP) complex between the Cas9 endonuclease and an "
        "engineered sgRNA containing a 20-nucleotide targeting sequence. Upon encountering a complementary protospacer "
        "adjacent motif (PAM), Cas9 initiates local DNA unwinding and directional R-loop formation from the PAM-proximal "
        "seed region toward the PAM-distal terminus.\n\n"
        "When mismatches occur between the sgRNA and target DNA, cleavage rates depend non-linearly on mismatch position. "
        "Current bioinformatic tools such as CFD and MIT scores treat mismatch penalties as independent additive factors. "
        "Consequently, they systematically overpredict cleavage at sites with contiguous PAM-distal mismatches and "
        "underpredict cleavage at paired transitional sites."
    )
    p1.insert_textbox(fitz.Rect(54, 230, 290, 720), col1_text, fontsize=9.5)
    
    col2_text = (
        "2. Biophysical Cleavage Mechanics\n\n"
        "The enzymatic cleavage pathway comprises four sequential states: (1) PAM recognition, (2) seed-region unwinding "
        "(bases 1-8), (3) non-target strand displacement and R-loop completion (bases 9-20), and (4) conformational activation "
        "of the HNH and RuvC nuclease domains.\n\n"
        "Cleavage occurs only when the R-loop reaches the 17th base pair, triggering an allosteric hinge movement that "
        "repositions the HNH catalytic residue His840 adjacent to the target strand scissile phosphate."
    )
    p1.insert_textbox(fitz.Rect(322, 230, 558, 720), col2_text, fontsize=9.5)
    
    # Page 2: Section 3 CasKin Kinetic Model
    p2 = doc.new_page(width=612, height=792)
    p2_col1 = (
        "3. Methodology: CasKin Kinetic Predictor\n\n"
        "The CasKin predictive framework models Cas9 R-loop formation as a one-dimensional Markov master equation over "
        "21 discrete intermediate states. Forward transition rates correspond to base-pair hybridization and Cas9 protein "
        "contact formation, whereas reverse rates govern bubble collapse and complex dissociation.\n\n"
        "1. Nearest-Neighbor Thermodynamic Stacking: Hybridization free energies are calculated using the SantaLucia "
        "DNA/RNA hybrid parameterization with explicit temperature and monovalent ion concentration corrections.\n\n"
        "2. Protein Interaction Potential: Cas9 bridge helix contacts contribute favorable stabilizing energy (-1.2 kcal/mol) "
        "specifically between nucleotides 3 and 7 of the seed region.\n\n"
        "3. Kinetic Rate Equations: The probability distribution over R-loop lengths is evolved using continuous-time "
        "matrix exponentiation to calculate steady-state cleavage flux."
    )
    p2.insert_textbox(fitz.Rect(54, 50, 290, 720), p2_col1, fontsize=9.5)
    
    p2_col2 = (
        "3.1 Guide-Target Alignment Matrix\n\n"
        "CasKin integrates an alignment matrix representing all 12 single-base mismatch categories (rA:dG, rU:dC, etc.) "
        "and single-nucleotide bulge loops. Mismatches in the seed region (positions 1-8) increase the energy barrier to "
        "forward propagation by +2.8 to +4.5 kcal/mol, severely suppressing transition to the catalytically competent state.\n\n"
        "3.2 Parameter Calibration\n\n"
        "Rate parameters were calibrated via Bayesian optimization on in vitro single-molecule FRET measurements of "
        "Cas9 dissociation kinetics using empirical transition priors."
    )
    p2.insert_textbox(fitz.Rect(322, 50, 558, 720), p2_col2, fontsize=9.5)
    
    # Page 3: Evaluation & Documented Limitations
    p3 = doc.new_page(width=612, height=792)
    p3_col1 = (
        "4. Experimental Evaluation\n\n"
        "We benchmarked CasKin against CFD, DeepCRISPR, and CRISPR-Net across 42 sgRNAs targeting human HEK293 and "
        "K562 cell lines with deep Guide-Seq profiling (12,840 validated genomic loci). CasKin achieved a top-tier "
        "AUROC of 0.941 and an Average Precision of 0.814, representing a 14.6% improvement in off-target precision.\n\n"
        "Crucially, false positive predictions for PAM-distal triple-mismatch sites were reduced by 62% compared to "
        "static CFD scoring matrices."
    )
    p3.insert_textbox(fitz.Rect(54, 50, 290, 400), p3_col1, fontsize=9.5)
    
    p3_lim = (
        "5. Documented Limitations & Model Boundaries\n\n"
        "We document several experimental and biological limitations of the CasKin model:\n\n"
        "- Epigenetic Chromatin Accessibility: CasKin models naked DNA biophysics and does not account for nucleosome "
        "occupancy, heterochromatin compaction, or histone methylation. In tightly packed heterochromatic regions, CasKin "
        "overpredicts off-target binding by approximately 22%.\n\n"
        "- Non-Canonical PAM Sites: The model is parameterized specifically for canonical 5'-NGG-3' PAMs. Predictions "
        "for non-canonical NAG and NGA PAM variants exhibit reduced accuracy (AUROC drops to 0.732).\n\n"
        "- Computational Complexity: Matrix exponentiation over 21 states requires 12 milliseconds per candidate sequence, "
        "rendering whole-genome scanning across 3 billion base pairs computationally intensive without GPU acceleration."
    )
    p3.insert_textbox(fitz.Rect(54, 420, 558, 720), p3_lim, fontsize=9.5)
    
    doc.save(filepath)
    doc.close()
    print(f"Saved {filepath}")


if __name__ == "__main__":
    create_cybersecurity_pdf("eval_dataset/cybersecurity_zerotrust.pdf")
    create_genomics_pdf("eval_dataset/genomics_crispr_editing.pdf")
