# Awesome-Embodied-AI

[![Stars](https://img.shields.io/github/stars/wadeKeith/Awesome-Embodied-AI?style=flat-square)](https://github.com/wadeKeith/Awesome-Embodied-AI/stargazers)
[![Forks](https://img.shields.io/github/forks/wadeKeith/Awesome-Embodied-AI?style=flat-square)](https://github.com/wadeKeith/Awesome-Embodied-AI/network/members)
[![Last Commit](https://img.shields.io/github/last-commit/wadeKeith/Awesome-Embodied-AI?style=flat-square)](https://github.com/wadeKeith/Awesome-Embodied-AI/commits/main)
[![License](https://img.shields.io/github/license/wadeKeith/Awesome-Embodied-AI?style=flat-square)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg?style=flat-square)](CONTRIBUTING.md)

A curated, actively maintained list of surveys, papers, datasets, simulators, benchmarks, toolkits, and project pages for embodied AI, robot learning, vision-language-action models, humanoids, and safety.

![Cover](Assets/cover.png)

## Why this repo

- `430+` curated resources across `10` major research and tooling tracks.
- Fast entry points for newcomers and practical links for researchers and builders.
- Community-maintained updates through pull requests and issue reports.

## Start here

- New to the field: begin with [Surveys](#surveys).
- Looking for policy and model work: jump to [Brain Models](#brain-models) and [VLA Models](#vla-models).
- Building systems: use [Simulators](#simulators), [Datasets](#datasets), and [Toolkits](#toolkits).
- Evaluating deployment risk: read [Safety](#safety).

See [CONTRIBUTING.md](CONTRIBUTING.md) to add a paper, fix a link, or propose a new section. If this repo is useful, please star it and cite it.

## Maintainers

Cheng Yin, Chenyu Yang, Zhiwen Hu, Yunxiang Mi, Weichen Lin, Yimeng Wang.

## Recent updates

- `2026-10-15`: added DeepThinkVLA and SimpleMemVLA to VLA Models, covering explicit reasoning and native-video memory.
- `2026-06-14`: added WAM representation/alignment, tactile foresight, humanoid loco-manipulation/navigation, VLA social safety, and embodied benchmark automation papers.
- `2026-06-13`: added recent WAM/VLA memory, real-time execution, force-aware manipulation, humanoid recovery, robot-learning safety, and in-context execution papers.
- `2026-06-12`: refreshed VLA/world-model manipulation, tactile VLA, embodied planners, humanoid self-modeling, embodied safety, simulators, and datasets.
- `2026-03-30`: added a dedicated Safety section with representative papers across perception, cognition, planning, interaction, and agentic systems.
- `2025-11-05`: expanded robotic code-as-policy and robotic in-context learning coverage.
- `2025-09-07`: refreshed surveys, perception, brain models, VLA models, and embodied RL entries.

## Table of Contents

- [Legend](#legend)
- [Surveys](#surveys)
- [Perception](#perception)
- [Brain Models](#brain-models)
- [VLA Models](#vla-models)
- [Embodied AI and RL](#embodied-ai-and-rl)
- [Robotic Code as Policy](#robotic-code-as-policy)
- [Robotic In-Context Learning](#robotic-in-context-learning)
- [Interaction and Humanoids](#interaction-and-humanoids)
- [Safety](#safety)
- [Simulators](#simulators)
- [Datasets](#datasets)
- [Toolkits](#toolkits)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)

## Legend

- [x] public code, dataset, benchmark, simulator, or toolkit is available.
- [ ] paper only, project page only, or no maintained public repo was found.
- A few foundational works appear in multiple sections when they clearly span more than one topic.

## Surveys

- Teleoperation of Humanoid Robots: A Survey [[Paper Link]](https://arxiv.org/pdf/2301.04317) [[Project Link]](https://humanoid-teleoperation.github.io) [2023]
- Deep Learning Approaches to Grasp Synthesis: A Review [[Paper Link]](https://arxiv.org/abs/2207.02556) [[Project Link]](https://rhys-newbury.github.io/projects/6dof/) [2023]
- A survey of embodied ai: From simulators to research tasks [[Paper Link]](https://arxiv.org/pdf/2103.04918) [2022]
- A Survey of Embodied Learning for Object-Centric Robotic Manipulation [[Paper Link]](https://arxiv.org/pdf/2408.11537) [[Project Link]](https://github.com/RayYoh/OCRM_survey) [2024]
- A Survey on Vision-Language-Action Models for Embodied AI [[Paper Link]](https://arxiv.org/abs/2405.14093) [2024]
- From Human Videos to Robot Manipulation: A Survey on Scalable Vision-Language-Action Learning with Human-Centric Data [[Paper Link]](https://arxiv.org/abs/2606.00054) [[Project Link]](https://aaronfengzy.github.io/HumanCentricToVLA-Survey/) [2026]
- World Models for Robotic Manipulation: A Survey [[Paper Link]](https://arxiv.org/abs/2606.00113) [2026]
- A Tutorial on World Models and Physical AI [[Paper Link]](https://arxiv.org/abs/2606.12783) [2026]
- Intelligent Automation for Embodied Benchmark Construction: Pipelines, Embodiments, Simulators, and Trends [[Paper Link]](https://arxiv.org/abs/2606.12207) [2026]
- World Action Models: The Next Frontier in Embodied AI [[Paper Link]](https://arxiv.org/abs/2605.12090) [[Project Link]](https://openmoss.github.io/Awesome-WAM/) [2026]
- Embodied Intelligence Toward Future Smart Manufacturing in the Era of AI Foundation Model [[Paper Link]](https://ieeexplore.ieee.org/document/10697107) [2024]
- Towards Generalist Robot Learning from Internet Video: A Survey [[Paper Link]](https://arxiv.org/abs/2404.19664) [2024]
- A Survey on Robotics with Foundation Models: toward Embodied AI [[Paper Link]](https://arxiv.org/abs/2402.02385) [2024]
- Toward General-Purpose Robots via Foundation Models: A Survey and Meta-Analysis [[Paper Link]](https://arxiv.org/abs/2312.08782) [[Project Link]](https://github.com/JeffreyYH/Awesome-Generalist-Robots-via-Foundation-Models) [2024]
- Robot Learning in the Era of Foundation Models: A Survey [[Paper Link]](https://arxiv.org/abs/2311.14379) [2023]
- Foundation Models in Robotics: Applications, Challenges, and the Future [[Paper Link]](https://arxiv.org/abs/2312.07843) [[Project Link]](https://github.com/robotics-survey/Awesome-Robotics-Foundation-Models) [2023]
- Large Language Models for Robotics: Opportunities, Challenges, and Perspectives [[Paper Link]](https://arxiv.org/abs/2401.04334) [2024]
- Awesome-Embodied-Agent-with-LLMs [[Project Link]](https://github.com/zchoi/Awesome-Embodied-Agent-with-LLMs) [2024]
- Awesome Embodied Vision [[Project Link]](https://github.com/ChanganVR/awesome-embodied-vision) [2024]
- Awesome Touch [[Project Link]](https://github.com/linchangyi1/Awesome-Touch) [2024]
- Grasp-Anything Project [[Project Link]](https://airvlab.github.io/grasp-anything/) [2024]
- GraspNet Project [[Project Link]](https://graspnet.net/anygrasp) [2024]
- Deep Generative Models for Offline Policy Learning:
  Tutorial, Survey, and Perspectives on Future Directions [[Paper Link]](https://arxiv.org/pdf/2402.13777) [[Project Link]](https://github.com/LucasCJYSDL/DGMs-for-Offline-Policy-Learning) [2024]
- Survey of Learning-based Approaches for Robotic
  In-Hand Manipulation [[Paper Link]](https://arxiv.org/pdf/2401.07915) [2024]
- A Survey of Optimization-based Task and Motion Planning: From Classical To Learning Approaches [[Paper Link]](https://arxiv.org/abs/2404.02817) [2024]
- Neural Scaling Laws in Robotics [[Paper Link]](https://arxiv.org/abs/2405.14005) [2025]
- Deep Reinforcement Learning for Robotics: A Survey of Real-World Successes [[Paper Link]](https://arxiv.org/abs/2408.03539) [2024]
- Aligning Cyber Space with Physical World: A Comprehensive Survey on Embodied AI [[Paper Link]](https://arxiv.org/abs/2407.06886) [[Project Link]](https://github.com/HCPLab-SYSU/Embodied_AI_Paper_List) [2024]
- Controllable Text Generation for Large Language Models: A Survey [[Paper Link]](https://arxiv.org/abs/2408.12599) [[Project Link]](https://github.com/IAAR-Shanghai/CTGSurvey) [2024]
- Bridging Language and Action A Survey of Language-Conditioned Robot Manipulation [[Paper Link]](https://arxiv.org/abs/2312.10807) [2023]

## Perception

- [ ] RGBGrasp: Image-based Object Grasping by Capturing Multiple Views during Robot Arm Movement with Neural Radiance Fields [[Paper Link]](https://arxiv.org/pdf/2311.16592) [[Project Link]](https://sites.google.com/view/rgbgrasp) [2024]
- [x] RGBManip: Monocular Image-based Robotic Manipulation through Active Object Pose Estimation [[Paper Link]](https://arxiv.org/pdf/2310.03478) [[Project Link]](https://github.com/hyperplane-lab/RGBManip) [2024]
- [x] ManipLLM: Embodied Multimodal Large Language Model for Object-Centric Robotic Manipulation [[Paper Link]](https://arxiv.org/abs/2312.16217) [[Project Link]](https://github.com/clorislili/ManipLLM) [2023]
- [x] Play to the Score: Stage-Guided Dynamic Multi-Sensory Fusion for Robotic Manipulation [[Paper Link]](https://arxiv.org/abs/2408.01366) [[Project Link]](https://gewu-lab.github.io/MS-Bot/) [2024]
- [ ] A Contact Model based on Denoising Diffusion to Learn Variable Impedance Control for Contact-rich Manipulation [[Paper Link]](https://arxiv.org/abs/2403.13221) [2024]
- [x] FoundationPose: Unified 6D Pose Estimation and Tracking of Novel Objects [[Paper Link]](https://openaccess.thecvf.com/content/CVPR2024/html/Wen_FoundationPose_Unified_6D_Pose_Estimation_and_Tracking_of_Novel_Objects_CVPR_2024_paper.html) [[Project Link]](https://github.com/NVlabs/FoundationPose) [2024]
- [x] BundleSDF: Neural 6-DoF Tracking and 3D Reconstruction of Unknown Objects [[Paper Link]](https://openaccess.thecvf.com/content/CVPR2023/html/Wen_BundleSDF_Neural_6-DoF_Tracking_and_3D_Reconstruction_of_Unknown_Objects_CVPR_2023_paper.html) [[Project Link]](https://github.com/NVlabs/BundleSDF) [2023]
- [x] TacDiffusion: Force-domain Diffusion Policy for Precise Tactile Manipulation [[Paper Link]](https://arxiv.org/abs/2409.11047) [[Project Link]](https://github.com/popnut123/TacDiffusion) [2024]
- [x] GelFusion: Enhancing Robotic Manipulation under Visual Constraints via Visuotactile Fusion [[Paper Link]](https://arxiv.org/abs/2505.07455) [[Project Link]](https://github.com/GelFusion/GelFusion) [2025]
- [ ] FTP-1: A Generalist Foundation Tactile Policy Across Tactile Sensors for Contact-Rich Manipulation [[Paper Link]](https://arxiv.org/abs/2606.13102) [2026]
- [ ] WT-UMI: Tactile-based Whole-Body Manipulation via Force-Supervised Contact-Aware Planning [[Paper Link]](https://arxiv.org/abs/2606.13232) [2026]
- [ ] TacForeSight: Force-Guided Tactile World Model for Contact-Rich Manipulation [[Paper Link]](https://arxiv.org/abs/2606.11184) [[Project Link]](https://tacforesight.github.io/ProjectPage) [2026]
- [ ] Blind Dexterous Grasping via Real2Sim2Real Tactile Policy Learning [[Paper Link]](https://arxiv.org/abs/2606.11767) [[Project Link]](https://dex-blind-grasp.github.io/) [2026]
- [x] FACTR 2: Learning External Force Sensing for Commodity Robot Arms Improves Policy Learning [[Paper Link]](https://arxiv.org/abs/2606.12406) [[Project Link]](https://jasonjzliu.com/factr2) [2026]
- [ ] Sparse2Act: Learning Action-Aligned Sparse 3D Representations for Cross-Domain Robot Manipulation [[Paper Link]](https://arxiv.org/abs/2606.12759) [2026]
- [x] EquiDexFlow: Contact-Grounded SE(3)-Equivariant Dexterous Grasp Generative Flows [[Paper Link]](https://arxiv.org/abs/2606.12728) [[Project Link]](https://clintonenwerem.com/equidexflow/) [2026]
- [x] Antipodal Robotic Grasping using Generative Residual Convolutional Neural Network [[Paper Link]](https://ieeexplore.ieee.org/abstract/document/9340777) [[Project Link]](https://github.com/skumra/robotic-grasping) [2020]
- [x] Touch begins where vision ends: Generalizable policies for contact-rich manipulation [[Paper Link]](https://arxiv.org/abs/2506.13762) [[Project Link]](https://github.com/Exiam6/ViTaL) [2025]

## Brain Models

- [x] A Simple Yet Effective Agent for Open-World Aerial Object Search [[Paper Link]](https://arxiv.org/abs/2611.34115) [[Project Link]](https://github.com/beilu-zhuma/SimpleUAV) [2026]
- [x] AgentRoboCritic: Understanding the Capability of Frontier Agents on Direct Robot Control [[Paper Link]](https://arxiv.org/abs/2611.26613) [[Project Link]](https://github.com/cxcscmu/AgentRoboCritic) [2026]
- [x] Spotter: Let the Embodied Model Lead, and the VLM Reflect for It [[Paper Link]](https://arxiv.org/abs/2609.36808) [[Project Link]](https://github.com/zqc3117/Spotter) [2026]
- [x] Think Twice, Act Once: Verifier-Guided Action Selection For Embodied Agents [[Paper Link]](https://arxiv.org/abs/2605.12620) [[Project Link]](https://github.com/nishadsinghi/vegas) [2026]
- [x] RACER: Rich Language-Guided Failure Recovery Policies for Imitation Learning [[Paper Link]](https://arxiv.org/abs/2409.14674) [[Project Link]](https://github.com/sled-group/RACER) [2024]
- [x] Errors are Useful Prompts: Instruction Guided Task Programming with Verifier-Assisted Iterative Prompting [[Paper Link]](https://arxiv.org/abs/2303.14100) [[Project Link]](https://github.com/ac-rad/xdl-generation) [2023]
- [x] Generalized Planning in PDDL Domains with Pretrained Large Language Models [[Paper Link]](https://arxiv.org/pdf/2305.11014) [[Project Link]](https://github.com/tomsilver/llm-genplan/) [2023]
- [x] QueST: Self-Supervised Skill Abstractions for Learning Continuous Control [[Paper Link]](https://arxiv.org/pdf/2407.15840) [[Project Link]](https://github.com/pairlab/QueST) [2024]
- [ ] Plan Diffuser: Grounding LLM Planners with Diffusion Models for Robotic Manipulation [[Paper Link]](https://openreview.net/pdf?id=2a3sgm5YeX) [2024]
- [ ] Action-Free Reasoning for Policy Generalization [[Paper Link]](https://arxiv.org/pdf/2502.03729) [[Project Link]](https://rad-generalization.github.io) [2025]
- [ ] Constraint-aware Visual Programming for Reactive and Proactive Robotic Failure Detection [[Paper Link]](https://arxiv.org/abs/2412.04455) [[Project Link]](https://zhoues.github.io/Code-as-Monitor/) [2024]
- [ ] DoReMi: Grounding Language Model by Detecting and Recovering from Plan-Execution Misalignment [[Paper Link]](https://arxiv.org/abs/2307.00329) [[Project Link]](https://sites.google.com/view/doremi-paper) [2023]
- [x] Chain-of-Thought Predictive Control [[Paper Link]](https://arxiv.org/abs/2304.00776) [[Project Link]](https://sites.google.com/view/cotpc) [2024]
- [x] CogACT: A Foundational Vision-Language-Action Model for Synergizing Cognition and Action in Robotic Manipulation [[Paper Link]](https://arxiv.org/abs/2411.19650) [[Project Link]](https://cogact.github.io) [2024]
- [x] ClevrSkills: Compositional Language and Visual Reasoning in Robotics [[Paper Link]](https://arxiv.org/abs/2411.09052) [[Project Link]](https://github.com/Qualcomm-AI-research/ClevrSkills) [2024]
- [x] RoboMatrix: A Skill-centric Hierarchical Framework for Scalable Robot Task Planning and Execution in Open-World [[Paper Link]](https://arxiv.org/abs/2412.00171) [[Project Link]](https://github.com/WayneMao/RoboMatrix) [2024]
- [x] Agent Priors-guided Policy Learning [[Paper Link]](https://arxiv.org/abs/2609.35690) [[Project Link]](https://github.com/Agentics-robotics/Agent-Priors-guided-Policy-Learning) [2026]
- [x] RepWAM: World Action Modeling with Representation Visual-Action Tokenizers [[Paper Link]](https://arxiv.org/abs/2606.13674) [[Project Link]](https://wdrink.github.io/RepWAM/) [2026]
- [x] LeWAM: Latent Evolving World Action Models [[Paper Link]](https://arxiv.org/abs/2609.27455) [[Project Link]](https://github.com/XuejiFang/LeWAM) [2026]
- [ ] WEAVER, Better, Faster, Longer: An Effective World Model for Robotic Manipulation [[Paper Link]](https://arxiv.org/abs/2606.13672) [[Project Link]](https://arnavkj1995.github.io/WEAVER/) [2026]
- [ ] NavWAM: A Navigation World Action Model for Goal-Conditioned Visual Navigation [[Paper Link]](https://arxiv.org/abs/2606.13494) [[Project Link]](https://dachii-azm.github.io/navwam/) [2026]
- [ ] MaskWAM: Unifying Mask Prompting and Prediction for World-Action Models [[Paper Link]](https://arxiv.org/abs/2606.13515) [2026]
- [ ] HiMem-WAM: Hierarchical Memory-Gated World Action Models for Robotic Manipulation [[Paper Link]](https://arxiv.org/abs/2606.10363) [2026]
- [ ] Making Foresight Actionable: Repurposing Representation Alignment in World Action Models [[Paper Link]](https://arxiv.org/abs/2606.12217) [[Project Link]](https://xpeng-robotics.github.io/agra) [2026]
- [ ] Dreaming when Necessary: Advancing World Action Models with Adaptive Multi-Modal Reasoning [[Paper Link]](https://arxiv.org/abs/2606.07089) [[Project Link]](https://nova-plan.github.io) [2026]
- [ ] PLUME: Probabilistic Latent Unified World Modeling and Parameter Estimation for Multi-Finger Manipulation [[Paper Link]](https://arxiv.org/abs/2606.11396) [[Project Link]](https://plume-world-model.github.io) [2026]
- [ ] EA-WM: Event-Aware World Models with Task-Specification Grounding for Long-Horizon Manipulation [[Paper Link]](https://arxiv.org/abs/2606.13053) [2026]
- [x] Scale Buys Interpolation, Structure Buys a Horizon: Certified Predictability for Equivariant World Models [[Paper Link]](https://arxiv.org/abs/2606.13092) [[Project Link]](https://github.com/TimothyWang418/se3-ejepa) [2026]
- [ ] DIRECT: When and Where Should You Allocate Test-Time Compute in Embodied Planners? [[Paper Link]](https://arxiv.org/abs/2606.12402) [2026]
- [ ] SERF: Spatiotemporal Environment and Robot Feature Map for Long-Horizon Mobile Manipulation [[Paper Link]](https://arxiv.org/abs/2606.12956) [[Project Link]](https://existentialrobotics.org/serf/) [2026]
- [ ] EWAM: An Enhanced World Action Model for Closed-Loop Online Adaptation in Embodied Intelligence [[Paper Link]](https://arxiv.org/abs/2606.12690) [2026]
- [ ] Action-Effect Memory Pretraining for Robot Manipulation [[Paper Link]](https://arxiv.org/abs/2606.12499) [2026]
- [ ] Foresight: Iterative Reasoning About Clues that Matter for Navigation [[Paper Link]](https://arxiv.org/abs/2606.12550) [[Project Link]](https://amrl.cs.utexas.edu/foresight) [2026]
- [ ] Retrieval-Augmented Robots via Retrieve-Reason-Act [[Paper Link]](https://arxiv.org/abs/2603.02688) [2026]
- [ ] Look Before You Leap: Unveiling the Power of GPT-4V in Robotic Vision-Language Planning [[Paper Link]](https://arxiv.org/abs/2311.17842) [[Project Link]](https://robot-vila.github.io) [2023]
- [x] Mobile ALOHA: Learning Bimanual Mobile Manipulation with Low-Cost Whole-Body Teleoperation [[Paper Link]](https://arxiv.org/abs/2401.02117) [[Project Link]](https://mobile-aloha.github.io/) [2024]
- [x] DexCap: Scalable and Portable Mocap Data Collection System for Dexterous Manipulation [[Paper Link]](https://arxiv.org/abs/2403.07788) [[Project Link]](https://github.com/j96w/DexCap) [2024]
- [x] HumanPlus: Humanoid Shadowing and Imitation from Humans [[Paper Link]](https://arxiv.org/abs/2406.10454) [[Project Link]](https://humanoid-ai.github.io/) [2024]
- [x] On Bringing Robots Home [[Paper Link]](https://arxiv.org/abs/2311.16098) [[Project Link]](https://github.com/notmahi/dobb-e) [2023]
- [x] Universal Manipulation Interface: In-The-Wild Robot Teaching Without In-The-Wild Robots [[Paper Link]](https://arxiv.org/abs/2402.10329) [[Project Link]](https://umi-gripper.github.io/) [2024]
- [x] Diffusion Policy: Visuomotor Policy Learning via Action Diffusion [[Paper Link]](https://arxiv.org/abs/2303.04137v4) [[Project Link]](https://diffusion-policy.cs.columbia.edu/) [2023]
- [x] Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware [[Paper Link]](https://arxiv.org/abs/2304.13705) [[Project Link]](https://tonyzhaozh.github.io/aloha/) [2023]
- [x] Surgical Robot Transformer (SRT): Imitation Learning for Surgical Tasks [[Paper Link]](https://arxiv.org/abs/2407.12998) [[Project Link]](https://surgical-robot-transformer.github.io/) [2024]
- [x] Large Language Models for Orchestrating Bimanual Robots [[Paper Link]](https://arxiv.org/abs/2404.02018)  [[Project Link]](https://labor-agent.github.io/)  [2024]
- [x] Do As I Can, Not As I Say: Grounding Language in Robotic Affordances [[Paper Link]](https://arxiv.org/abs/2204.01691)  [[Project Link]](https://say-can.github.io)  [2022]
- [x] ManipLLM: Embodied MLLM for Object-Centric Robotic Manipulation [[Paper Link]](https://arxiv.org/abs/2312.16217)  [[Project Link]](https://github.com/clorislili/ManipLLM)  [2023]
- [x] 3D Diffusion Policy:Generalizable Visuomotor Policy Learning via Simple 3D Representations [[Paper Link]](https://arxiv.org/abs/2403.03954)  [[Project Link]](https://github.com/YanjieZe/3D-Diffusion-Policy)  [2024]
- [x] Prediction with Action: Visual Policy Learning via Joint Denoising Process [[Paper Link]](https://arxiv.org/abs/2411.18179)  [[Project Link]](https://github.com/Robert-gyj/Prediction_with_Action)  [2024]
- [x] Real-World Humanoid Locomotion with Reinforcement Learning [[Paper Link]](https://arxiv.org/abs/2303.03381)  [[Project Link]](https://github.com/kyegomez/HLT)  [2023]
- [ ] Humanoid Locomotion as Next Token Prediction [[Paper Link]](https://arxiv.org/abs/2402.19469)  [2024]
- [x] OpenVLThinker: An Early Exploration to Complex Vision-Language Reasoning via Iterative Self-Improvement [[Paper Link]](https://arxiv.org/abs/2503.17352)  [[Project Link]](https://github.com/yihedeng9/OpenVLThinker)  [2025]
- [x] LMM-R1: Empowering 3B LMMs with Strong Reasoning Abilities Through Two-Stage Rule-Based RL [[Paper Link]](https://arxiv.org/abs/2503.07536)  [[Project Link]](https://github.com/TideDra/lmm-r1)  [2025]
- [ ] Disentangled World Models: Learning to Transfer Semantic Knowledge from Distracting Videos for Reinforcement Learning [[Paper Link]](https://arxiv.org/abs/2503.08751)  [2025]
- [ ] VTAO-BiManip: Masked Visual-Tactile-Action Pre-training with Object Understanding for Bimanual Dexterous Manipulation [[Paper Link]](https://arxiv.org/abs/2501.03606)  [2025]
- [x] Learning Human-to-Humanoid Real-Time Whole-Body Teleoperation [[Paper Link]](https://arxiv.org/abs/2403.04436)  [[Project Link]](https://github.com/LeCAR-Lab/human2humanoid)  [2024]
- [ ] On the Modeling Capabilities of Large Language Models for Sequential Decision Making [[Paper Link]](https://arxiv.org/abs/2410.05656)  [2024]
- [x] RL-VLM-F: Reinforcement Learning from Vision Language Foundation Model Feedback [[Paper Link]](https://arxiv.org/abs/2402.03681)  [[Project Link]](https://github.com/yufeiwang63/RL-VLM-F)  [2024]
- [ ] Embodied Task Planning with Large Language Models [[Paper Link]](https://arxiv.org/abs/2307.01848)  [2023]
- [ ] RoboGPT: an intelligent agent of making embodied long-term decisions for daily instruction tasks [[Paper Link]](https://arxiv.org/abs/2311.15649)  [2023]
- [x] SwiftSage: A Generative Agent with Fast and Slow Thinking for Complex Interactive Tasks [[Paper Link]](https://arxiv.org/abs/2305.17390)  [[Project Link]](https://swiftsage.github.io)  [2023]
- [ ] An Interactive Agent Foundation Model [[Paper Link]](https://arxiv.org/abs/2402.05929)  [2024]
- [x] Chameleon: Plug-and-Play Compositional Reasoning with Large Language Models [[Paper Link]](https://arxiv.org/abs/2304.09842)  [[Project Link]](https://chameleon-llm.github.io)  [2023]
- [x] Octopus: Embodied Vision-Language Programmer from Environmental Feedback [[Paper Link]](https://arxiv.org/abs/2310.08588)  [[Project Link]](https://choiszt.github.io/Octopus/)  [2023]
- [ ] RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control [[Paper Link]](https://arxiv.org/abs/2307.15818)  [2023]
- [x] OpenVLA: An Open-Source Vision-Language-Action Model [[Paper Link]](https://arxiv.org/abs/2406.09246)  [[Project Link]](https://openvla.github.io)  [2024]
- [x] π0: A Vision-Language-Action Flow Model for General Robot Control [[Paper Link]](https://arxiv.org/abs/2410.24164)  [[Project Link]](https://github.com/Physical-Intelligence/openpi)  [2024]
- [x] Embodied-Reasoner: Synergizing Visual Search, Reasoning, and Action for Embodied Interactive Tasks[[Paper Link]](https://arxiv.org/abs/2503.21696)  [[Project Link]](https://github.com/zwq2018/embodied_reasoner)  [2025]
- [ ] DoorBot: Closed-Loop Task Planning and Manipulation for Door Opening in the Wild with Haptic Feedback [[Paper Link]](https://arxiv.org/abs/2504.09358) [2025]
- [x] IMPACT: Intelligent Motion Planning with Acceptable Contact Trajectories via Vision-Language Models [[Paper Link]](https://arxiv.org/abs/2503.10110)  [[Project Link]](https://impact-planning.github.io) [2025]
- [ ] Collision-inclusive Manipulation Planning for Occluded Object Grasping via Compliant Robot Motions [[Paper Link]](https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=11091413) [2025]
- [ ] Harnessing the Synergy between Pushing, Grasping, and Throwing to Enhance Object Manipulation in Cluttered Scenarios [[Paper Link]](https://ieeexplore.ieee.org/abstract/document/10610548) [2024]
- [x] GraspGPT: Leveraging Semantic Knowledge from a Large Language Model for Task-Oriented Grasping [[Paper Link]](https://ieeexplore.ieee.org/abstract/document/10265134)  [[Project Link]](https://github.com/mkt1412/GraspGPT_public) [2023]

## VLA Models

- [x] Real-Time VLAs with World Model Foresight [[Paper Link]](https://arxiv.org/abs/2612.17132) [[Project Link]](https://github.com/ky-ji/WM4VLA) [2026]
- [x] Test-time Sparsity for Extreme Fast Action Diffusion [[Paper Link]](https://arxiv.org/abs/2605.13316) [[Project Link]](https://github.com/ky-ji/Test-time-Sparsity) [2026]
- [x] DyQ-VLA: Dynamic Quantization and Compensation for VLA models with Runtime Error Awareness [[Paper Link]](https://arxiv.org/abs/2603.07904) [[Project Link]](https://github.com/zhengzihaoPKU/DyQ-VLA) [2026]
- [x] Sparse ActionGen: Accelerating Diffusion Policy with Real-time Pruning [[Paper Link]](https://arxiv.org/abs/2601.12894) [[Project Link]](https://github.com/ky-ji/SAG) [2026]
- [x] Block-wise Adaptive Caching for Accelerating Diffusion Policy [[Paper Link]](https://arxiv.org/abs/2506.13456) [[Project Link]](https://github.com/ky-ji/BAC) [2025]
- [ ] π\*0.6: a VLA That Learns From Experience [[Blog Link]](https://arxiv.org/abs/2511.14759) [[Project Link]](https://www.physicalintelligence.company/blog/pistar06) [2025]
- [ ] Gemini Robotics 1.5: Pushing the Frontier of Generalist Robots with Advanced Embodied Reasoning, Thinking, and Motion Transfer [[Paper Link]](https://arxiv.org/abs/2510.03342) [2025]
- [ ] Igniting VLMs toward the Embodied Space [[Paper Link]](https://arxiv.org/abs/2509.11766) [[Project Link]](https://github.com/X-Square-Robot/wall-x) [2025]
- [ ] MolmoAct: Action Reasoning Models that can Reason in Space [[Paper Link]](https://arxiv.org/abs/2508.07917) [[Project Link]](https://github.com/allenai/molmoact) [2025]
- [ ] GR-3 Technical Report [[Paper Link]](https://arxiv.org/abs/2507.15493) [[Project Link]](https://seed.bytedance.com/GR3) [2025]
- [ ] SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics [[Paper Link]](https://arxiv.org/abs/2506.01844) [[Project Link]](https://github.com/huggingface/lerobot) [2025]
- [ ] π0.5: a VLA with Open-World Generalization [[Paper Link]](https://arxiv.org/abs/2504.16054) [[Project Link]](https://www.physicalintelligence.company/blog/pi05) [2025]
- [x] SimpleMemVLA: A Simple but Effective Native-Video Memory for Vision-Language-Action Models [[Paper Link]](https://arxiv.org/abs/2609.05533) [[Project Link]](https://github.com/OpenBMB/SimpleMemVLA) [2026]
- [x] DeepThinkVLA: Enhancing Reasoning Capability of Vision-Language-Action Models [[Paper Link]](https://arxiv.org/abs/2511.15669) [[Project Link]](https://github.com/OpenBMB/DeepThinkVLA) [2025]
- [ ] Qwen-VLA: Unifying Vision-Language-Action Modeling across Tasks, Environments, and Robot Embodiments [[Paper Link]](https://arxiv.org/abs/2605.30280) [[Project Link]](https://github.com/QwenLM/Qwen-VLA) [2026]
- [ ] Improving Robotic Generalist Policies via Flow Reversal Steering [[Paper Link]](https://arxiv.org/abs/2606.13675) [2026]
- [ ] GIVE: Grounding Human Gestures in Vision-Language-Action Models [[Paper Link]](https://arxiv.org/abs/2606.13435) [[Project Link]](https://luis-cloud-sg.github.io/GIVE-project/) [2026]
- [ ] Real-Time Execution with Autoregressive Policies [[Paper Link]](https://arxiv.org/abs/2606.13355) [2026]
- [ ] AIR-VLA+: Decoupling Movement and Manipulation via Cascaded Dual-Action Decoders with Asymmetric MoE for Aerial Robots [[Paper Link]](https://arxiv.org/abs/2606.12859) [2026]
- [ ] GeoHAT: Geometry-Adaptive Hybrid Action Transformer for Mobile Manipulation [[Paper Link]](https://arxiv.org/abs/2606.13394) [2026]
- [ ] EmbodiSteer: Steering Embodiment-Agnostic Visuomotor Policies with Joint-Space Guidance for Zero-Shot Cross-Embodiment Deployment [[Paper Link]](https://arxiv.org/abs/2606.12965) [[Project Link]](https://frankwang67.github.io/EmbodiSteer-Page) [2026]
- [x] Psi0: An Open Foundation Model Towards Universal Humanoid Loco-Manipulation [[Paper Link]](https://arxiv.org/abs/2603.12263) [[Project Link]](https://github.com/physical-superintelligence-lab/Psi0) [2026]
- [ ] LabVLA: Grounding Vision-Language-Action Models in Scientific Laboratories [[Paper Link]](https://arxiv.org/abs/2606.13578) [2026]
- [ ] muVLA: On Recurrent Memory for Partially Observable Manipulation in VLA Models [[Paper Link]](https://arxiv.org/abs/2606.12497) [[Project Link]](https://avanturist322.github.io/mu-vla/) [2026]
- [ ] APT: Action Expert Pretraining Improves Instruction Generalization of Vision-Language-Action Policies [[Paper Link]](https://arxiv.org/abs/2606.12366) [[Project Link]](https://xukechun.github.io/papers/APT/) [2026]
- [ ] Learning What to Say to Your VLA: Mostly Harmless Vision Language Action Model Steering [[Paper Link]](https://arxiv.org/abs/2606.12299) [2026]
- [ ] Bridging the Morphology Gap: Adapting VLA Models to Dexterous Manipulation via Intent-Conditioned Fine-Tuning [[Paper Link]](https://arxiv.org/abs/2606.12109) [2026]
- [ ] DAM-VLA: Decoupled Asynchronous Multimodal Vision Language Action model [[Paper Link]](https://arxiv.org/abs/2606.12105) [[Project Link]](https://intuitive-robots.github.io/DAM-VLA/) [2026]
- [ ] TacCoRL: Integrating Tactile Feedback into VLA via Simulation [[Paper Link]](https://arxiv.org/abs/2606.11743) [[Project Link]](https://tac-corl.github.io/) [2026]
- [ ] World Pilot: Steering Vision-Language-Action Models with World-Action Priors [[Paper Link]](https://arxiv.org/abs/2606.12403) [2026]
- [ ] CHORUS: Decentralized Multi-Embodiment Collaboration with One VLA Policy [[Paper Link]](https://arxiv.org/abs/2606.12352) [2026]
- [ ] ProgressVLA: Progress-Guided Diffusion Policy for Vision-Language Robotic Manipulation [[Paper Link]](https://arxiv.org/abs/2603.27670) [2026]
- [ ] LEGS: Fine-Tuning Teleop-Free VLAs for Humanoid Loco-manipulation in an Embodied Gaussian Splatting World [[Paper Link]](https://arxiv.org/abs/2606.01458) [[Project Link]](https://legsvla.github.io/) [2026]
- [x] ACoT-VLA: Action Chain-of-Thought for Vision-Language-Action Models [[Paper Link]](https://arxiv.org/abs/2601.11404) [[Project Link]](https://github.com/AgibotTech/ACoT-VLA) [2026]
- [x] DySL-VLA: Efficient Vision-Language-Action Model Inference via Dynamic-Static Layer-Skipping for Robot Manipulation [[Paper Link]](https://arxiv.org/abs/2602.22896) [[Project Link]](https://github.com/PKU-SEC-Lab/DYSL_VLA) [2026]
- [x] ActiveVLA: Injecting Active Perception into Vision-Language-Action Models for Precise 3D Robotic Manipulation [[Paper Link]](https://arxiv.org/abs/2601.08325) [[Project Link]](https://github.com/ZhenyangLiu/ActiveVLA-Injecting-Active-Perception-into-VLA) [2026]
- [x] WholeBodyVLA: Towards Unified Latent VLA for Whole-Body Loco-Manipulation Control [[Paper Link]](https://arxiv.org/abs/2512.11047) [[Project Link]](https://github.com/OpenDriveLab/WholebodyVLA) [2026]
- [ ] Guide, Think, Act: Interactive Embodied Reasoning in Vision-Language-Action Models [[Paper Link]](https://arxiv.org/abs/2605.13632) [[Project Link]](https://signalispupupu.github.io/GTA-VLA_ProjPage/) [2026]
- [ ] Towards Long-horizon Embodied Agents with Tool-Aligned Vision-Language-Action Models [[Paper Link]](https://arxiv.org/abs/2605.13119) [2026]
- [x] RDT-1B: A DIFFUSION FOUNDATION MODEL FOR BIMANUAL MANIPULATION [[Paper Link]](https://arxiv.org/pdf/2410.07864) [[Project Link]](https://github.com/thu-ml/RoboticsDiffusionTransformer) [2024]
- [x] π0: A Vision-Language-Action Flow Model for General Robot Control [[Paper Link]](https://arxiv.org/pdf/2410.24164) [[Project Link]](https://github.com/Physical-Intelligence/openpi) [2024]
- [x] DexGraspNet 2.0: Learning Generative Dexterous Grasping in Large-scale Synthetic Cluttered Scenes [[Paper Link]](https://arxiv.org/pdf/2410.23004) [[Project Link]](https://github.com/PKU-EPIC/DexGraspNet2) [2024]
- [x] Yell At Your Robot: Improving On-the-Fly from Language Corrections [[Paper Link]](https://arxiv.org/abs/2403.12910) [[Project Link]](https://github.com/yay-robot/yay_robot) [2024]
- [x] Perceiver-Actor: A Multi-Task Transformer for Robotic Manipulation [[Paper Link]](https://arxiv.org/abs/2209.05451) [[Project Link]](https://github.com/peract/peract#download) [2022]
- [x] Q-attention: Enabling Efficient Learning for Vision-based Robotic Manipulation [[Paper Link]](https://arxiv.org/abs/2105.14829) [[Project Link]](https://github.com/stepjam/ARM) [2022]
- [x] RVT: Robotic View Transformer for 3D Object Manipulation [[Paper Link]](https://arxiv.org/pdf/2306.14896) [[Project Link]](https://github.com/NVlabs/RVT) [2023]
- [ ] UP-VLA: A Unified Understanding and Prediction Model for Embodied Agent [[Paper Link]](https://arxiv.org/pdf/2501.18867) [2025]
- [x] Universal Actions for Enhanced Embodied Foundation Models [[Paper Link]](https://arxiv.org/abs/2501.10105) [[Project Link]](https://github.com/2toinf/UniAct) [2025]
- [x] OpenVLA: An Open-Source Vision-Language-Action Model [[Paper Link]](https://arxiv.org/abs/2406.09246) [[Project Link]](https://openvla.github.io) [2024]
- [x] AnyPlace: Learning Generalized Object Placement for Robot Manipulation [[Paper Link]](https://www.arxiv.org/abs/2502.04531) [[Project Link]](https://any-place.github.io/) [2025]
- [x] Robotic Control via Embodied Chain-of-Thought Reasoning [[Paper Link]](https://arxiv.org/abs/2407.08693) [[Project Link]](https://embodied-cot.github.io) [2024]
- [ ] Revisiting Embodied Chain-of-Thought for Generalizable Robot Manipulation [[Paper Link]](https://arxiv.org/abs/2606.03784) [2026]
- [x] Language-Guided Object-Centric Diffusion Policy for Collision-Aware Robotic Manipulation [[Paper Link]](https://arxiv.org/pdf/2407.00451) [2024]
- [x] Hierarchical Diffusion Policy: manipulation trajectory generation via contact guidance [[Paper Link]](https://arxiv.org/pdf/2411.12982) [[Project Link]](https://github.com/dexin-wang/Hierarchical-Diffusion-Policy) [2024]
- [x] DexVLA: Vision-Language Model with Plug-In Diffusion Expert for General Robot Control [[Paper Link]](https://arxiv.org/abs/2502.05855) [[Project Link]](https://github.com/juruobenruo/DexVLA) [2025]
- [ ] RoboGrasp: A Universal Grasping Policy for Robust Robotic Control [[Paper Link]](https://arxiv.org/abs/2502.03072) [2025]
- [ ] Improving Vision-Language-Action Model with Online Reinforcement Learning [[Paper Link]](https://arxiv.org/abs/2501.16664) [2025]
- [ ] RoboHorizon: An LLM-Assisted Multi-View World Model for Long-Horizon Robotic Manipulation [[Paper Link]](https://arxiv.org/abs/2501.06605) [2025]
- [x] Equivariant Diffusion Policy [[Paper Link]](https://arxiv.org/abs/2407.01812) [[Project Link]](https://equidiff.github.io) [2024]
- [x] FAST: Efficient Action Tokenization for Vision-Language-Action Models [[Paper Link]](https://arxiv.org/abs/2501.09747) [[Project Link]](https://www.pi.website/research/fast) [2025]
- [ ] Gemini Robotics: Bringing AI into the Physical World [[Paper Link]](https://storage.googleapis.com/deepmind-media/gemini-robotics/gemini_robotics_report.pdf) [2025]
- [ ] RT-H: Action Hierarchies Using Language [[Paper Link]](https://arxiv.org/abs/2403.01823) [[Project Link]](https://rt-hierarchy.github.io) [2024]
- [ ] AgiBot World Colosseo: A Large-scale Manipulation Platform for Scalable and Intelligent Embodied Systems [[Paper Link]](https://arxiv.org/abs/2503.06669) [[Project Link]](https://agibot-world.com) [2025]
- [x] OK-Robot: What Really Matters in Integrating Open-Knowledge Models for Robotics [[Paper Link]](https://arxiv.org/abs/2401.12202)  [[Project Link]](https://ok-robot.github.io)  [2024]
- [x] VoxPoser: Composable 3D Value Maps for Robotic Manipulation with Language Models[[Paper Link]](https://arxiv.org/abs/2307.05973)  [[Project Link]](https://voxposer.github.io/)  [2023]
- [x] ReKep: Spatio-Temporal Reasoning of Relational Keypoint Constraints for Robotic Manipulation[[Paper Link]](https://arxiv.org/abs/2409.01652)  [[Project Link]](https://rekep-robot.github.io/)  [2024]
- [x] Helpful DoggyBot: Open-World Object Fetching using Legged Robots and Vision-Language Models[[Paper Link]](https://arxiv.org/abs/2410.00231)  [[Project Link]](https://helpful-doggybot.github.io/)  [2024]
- [x] Look Before You Leap: Unveiling the Power of GPT-4V in Robotic Vision-Language Planning[[Paper Link]](https://arxiv.org/abs/2311.17842)  [[Project Link]](https://robot-vila.github.io/)  [2023]
- [x] Octo: An Open-Source Generalist Robot Policy[[Paper Link]](https://arxiv.org/abs/2405.12213v2)  [[Project Link]](https://octo-models.github.io)  [2024]
- [x] Vision-Language Foundation Models as Effective Robot Imitators[[Paper Link]](https://arxiv.org/abs/2311.01378)  [[Project Link]](https://roboflamingo.github.io)  [2023]
- [x] RT-1: Robotics Transformer for Real-World Control at Scale [[Paper Link]](https://arxiv.org/abs/2212.06817) [[Project Link]](https://robotics-transformer1.github.io/) [2022]
- [x] PaLM-E: An Embodied Multimodal Language Model [[Paper Link]](https://arxiv.org/abs/2303.03378) [[Project Link]](https://palm-e.github.io/) [2023]
- [x] RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control [[Paper Link]](https://arxiv.org/abs/2307.15818) [[Project Link]](https://robotics-transformer2.github.io/) [2023]
- [x] ALOHA Unleashed: A Simple Recipe for Robot Dexterity [[Paper Link]](https://arxiv.org/abs/2410.13126) [[Project Link]](https://aloha-unleashed.github.io/) [2024]
- [ ] Learning Universal Policies via Text-Guided Video Generation [[Paper Link]](https://arxiv.org/abs/2302.00111) [2023]
- [x] Unleashing Large-Scale Video Generative Pre-training for Visual Robot Manipulation [[Paper Link]](https://arxiv.org/abs/2312.13139) [[Project Link]](https://github.com/bytedance/GR-1) [2023]
- [x] GR-2: A Generative Video-Language-Action Model with Web-Scale Knowledge for Robot Manipulation [[Paper Link]](https://arxiv.org/abs/2410.06158) [[Project Link]](https://gr2-manipulation.github.io/) [2024]
- [x] Scaling Proprioceptive-Visual Learning with Heterogeneous Pre-trained Transformers [[Paper Link]](https://arxiv.org/abs/2409.20537) [[Project Link]](https://github.com/liruiw/hpt) [2024]
- [x] RDT-1B: a Diffusion Foundation Model for Bimanual Manipulation [[Paper Link]](https://arxiv.org/abs/2410.07864) [[Project Link]](https://rdt-robotics.github.io/rdt-robotics/) [2024]
- [ ] VTLA: Vision-Tactile-Language-Action Model with Preference Learning for Insertion Manipulation [[Paper Link]](https://arxiv.org/abs/2505.09577) [2025]
- [ ] Chain-of-Modality: Learning Manipulation Programs from Multimodal Human Videos with Vision-Language-Models [[Paper Link]](https://arxiv.org/abs/2504.13351) [2025]

## Embodied AI and RL

- [x] llama-lora-finetuner: LoRA Fine-Tuning of Llama 3.1 8B as an ALFWorld Household Task Planner [[Project Link]](https://github.com/yu-ken0207/llama-lora-finetuner) [2026]
- [ ] Effective Parameters, Real Behavior: Renormalization for Robotics -- From Infinite Electron Mass to Sim-to-Real Gap [[Paper Link]](https://arxiv.org/abs/2607.24079) [2026]
- [ ] Mana: Dexterous Manipulation of Articulated Tools [[Paper Link]](https://arxiv.org/abs/2606.13677) [[Project Link]](https://zhaohengyin.github.io/mana) [2026]
- [ ] See Selectively, Act Adaptively: Dual-Level Structural Decomposition for Bimanual Robot Manipulation [[Paper Link]](https://arxiv.org/abs/2606.13279) [2026]
- [ ] Y-BotFrame: An Extensible Embodied Agent Framework for Quadruped Robot Assistants [[Paper Link]](https://arxiv.org/abs/2606.13049) [2026]
- [ ] UniIntervene: Agentic Intervention for Efficient Real-World Reinforcement Learning [[Paper Link]](https://arxiv.org/abs/2606.12372) [[Project Link]](https://denghaoyuan123.github.io/UniIntervene-project/) [2026]
- [ ] Ambient Diffusion Policy: Imitation Learning from Suboptimal Data in Robotics [[Paper Link]](https://arxiv.org/abs/2606.12365) [[Project Link]](https://ambient-diffusion-policy.github.io/) [2026]
- [ ] Critic Architecture Matters: Dual vs. Unified Critics for Humanoid Loco-Manipulation [[Paper Link]](https://arxiv.org/abs/2606.11891) [2026]
- [x] Aligning Diffusion Behaviors with Q-functions for Efficient Continuous Control [[Paper Link]](https://arxiv.org/abs/2407.09024) [[Project Link]](https://github.com/thu-ml/Efficient-Diffusion-Alignment) [2024]
- [ ] MENTOR: Mixture-of-Experts Network with Task-Oriented Perturbation for Visual Reinforcement Learning [[Paper Link]](https://arxiv.org/abs/2410.14972) [[Project Link]](https://suninghuang19.github.io/mentor_page/) [2024]
- [x] Precise and Dexterous Robotic Manipulation via Human-in-the-Loop Reinforcement Learning [[Paper Link]](https://arxiv.org/abs/2410.21845)  [[Project Link]](https://hil-serl.github.io/)  [2024]
- [x] Reactive Diffusion Policy: Slow-Fast Visual-Tactile Policy Learning for Contact-Rich Manipulation [[Paper Link]](https://arxiv.org/abs/2503.02881) [[Project Link]](https://github.com/xiaoxiaoxh/reactive_diffusion_policy) [2025]
- [ ] Adaptive Wiping: Adaptive contact-rich manipulation through few-shot imitation learning with Force-Torque feedback and pre-trained object representations [[Paper Link]](https://ieeexplore.ieee.org/abstract/document/10752344) [2024]

## Robotic Code as Policy
- [ ] Functional Cache Grafting: Robust and Rapid Code-Policy Synthesis for Embodied Agents [[Paper Link]](https://arxiv.org/abs/2606.13097) [2026]

- [x] CodeDiffuser: Attention-Enhanced Diffusion Policy  via VLM-Generated Code for Instruction Ambiguity [[Paper Link]](https://robopil.github.io/code-diffuser/media/pdf/main.pdf) [[Project Link]](https://robopil.github.io/code-diffuser/) [2025]

- [x] Embodied large language models enable robots to complete complex tasks in unpredictable environments [[Paper Link]](https://www.nature.com/articles/s42256-025-01005-x) [[Project Link]](https://github.com/ruaridhmon/ELLMER) [2025]

- [ ] Maestro: Orchestrating Robotics Modules with Vision-Language Models for Zero-Shot Generalist Robots [[Paper Link]](https://maestro-robot.github.io/static/Maestro.pdf) [2025]

- [x] Code as Policies: Language Model Programs for Embodied Control [[Paper Link]](https://arxiv.org/pdf/2209.07753) [[Project Link]](https://code-as-policies.github.io) [2023]

- [x] Manipulate-Anything: Automating Real-World Robots using Vision-Language Models [[Paper Link]](https://arxiv.org/pdf/2406.18915) [[Project Link]](https://robot-ma.github.io) [2024]


## Robotic In-Context Learning
- [x] In-Context Learning Enables Robot Action Prediction in LLMs [[Paper Link]](https://arxiv.org/pdf/2410.12782) [[Project Link]](https://davidyyd.github.io/roboprompt/) [2025]
- [ ] VICX: Generalizable Robot Manipulation via Video Generation and In-Context Operator Network [[Paper Link]](https://arxiv.org/abs/2606.12028) [[Project Link]](https://scaling-group.github.io/vicx/) [2026]

## Interaction and Humanoids

- [x] Gamma-Zero (γ₀): A Coarse-to-Fine World-Action Model for Humanoid Loco-Manipulation [[Paper Link]](https://arxiv.org/abs/2612.44265) [[Project Link]](https://github.com/Gamma-Robot/Gamma-Zero) [2026]
- [ ] MotionWAM: Towards Foundation World Action Models for Real-Time Humanoid Loco-Manipulation [[Paper Link]](https://arxiv.org/abs/2606.09215) [2026]
- [ ] GuideWalk: Learning Unified Autonomous Navigation and Locomotion for Humanoid Robots across Versatile Terrains [[Paper Link]](https://arxiv.org/abs/2606.10449) [2026]
- [x] RoboNaldo: Accurate, Stable and Powerful Humanoid Soccer Shooting via Motion-Guided Curriculum Reinforcement Learning [[Paper Link]](https://arxiv.org/abs/2606.11092) [[Project Link]](https://opendrivelab.com/RoboNaldo) [2026]
- [ ] GenHOI: Contact-Aware Humanoid-Object Interaction by Imitating Generated Videos without Task-Specific Training [[Paper Link]](https://arxiv.org/abs/2606.12995) [2026]
- [ ] Stubborn: A Streamlined and Unified Reinforcement Learning Framework for Robust Motion Tracking and Fall Recovery for Humanoids [[Paper Link]](https://arxiv.org/abs/2606.12814) [[Project Link]](https://aislab-sustech.github.io/Stubborn/) [2026]
- [ ] Proprioceptive-visual correspondence enables self-other distinction in humanoid robots [[Paper Link]](https://arxiv.org/abs/2606.13222) [[Project Link]](https://euron-zc.github.io/humanoid-self-model/) [2026]
- [ ] Learning Whole-Body Humanoid Locomotion via Motion Generation and Motion Tracking [[Paper Link]](https://arxiv.org/abs/2604.17335) [[Project Link]](https://wholebodylocomotion.github.io/) [2026]
- [ ] Scalable and General Whole-Body Control for Cross-Humanoid Locomotion [[Paper Link]](https://arxiv.org/abs/2602.05791) [[Project Link]](https://xhugwbc.github.io/) [2026]
- [ ] Humanoid Manipulation Interface: Humanoid Whole-Body Manipulation from Robot-Free Demonstrations [[Paper Link]](https://arxiv.org/abs/2602.06643) [[Project Link]](https://humanoid-manipulation-interface.github.io/) [2026]
- [ ] ULTRA: Unified Multimodal Control for Autonomous Humanoid Whole-Body Loco-Manipulation [[Paper Link]](https://arxiv.org/abs/2603.03279) [[Project Link]](https://ultra-humanoid.github.io/) [2026]
- [x] SUGAR: A Scalable Human-Video-Driven Generalizable Humanoid Loco-Manipulation Learning Framework [[Paper Link]](https://arxiv.org/abs/2605.20373) [[Project Link]](https://tianshuwu.github.io/sugar-humanoid/) [2026]
- [x] OASIS: From Simulation Data Collection to Real-World Humanoid Loco-Manipulation [[Paper Link]](https://arxiv.org/abs/2606.08548) [[Project Link]](https://oasis-humanoid.github.io/) [2026]
- [ ] HumanoidMimicGen: Data Generation for Loco-Manipulation via Whole-Body Planning [[Paper Link]](https://arxiv.org/abs/2605.27724) [[Project Link]](https://humanoidmimicgen.github.io/) [2026]
- [x] Learning to Learn Faster from Human Feedback with Language Model Predictive Control [[Paper Link]](https://arxiv.org/abs/2402.11450) [[Project Link]](https://robot-teaching.github.io) [2024]
- [ ] ELEGNT: Expressive and Functional Movement Design for Non-anthropomorphic Robot [[Paper Link]](https://arxiv.org/abs/2501.12493) [[Project Link]](https://machinelearning.apple.com/research/elegnt-expressive-functional-movement) [2025]
- [ ] Generative Expressive Robot Behaviors using Large Language Models [[Paper Link]](https://arxiv.org/abs/2401.14673) [[Project Link]](https://generative-expressive-motion.github.io/) [2024]
- [ ] A Generative Model to Embed Human Expressivity into Robot Motions [[Paper Link]](https://www.mdpi.com/1424-8220/24/2/569) [2024]
- [ ] Exploring the Design Space of Extra-Linguistic Expression for Robots [[Paper Link]](https://arxiv.org/abs/2306.15828) [2023]
- [ ] Collection of Metaphors for Human-Robot Interaction [[Paper Link]](https://dl.acm.org/doi/10.1145/3461778.3462060) [2021]

- [x] RHINO: Learning Real-Time Humanoid-Human-Object Interaction from Human Demonstrations [[Paper Link]](https://arxiv.org/abs/2502.13134) [[Project Link]](https://humanoid-interaction.github.io/) [2025]
- [x] ASAP: Aligning Simulation and Real-World Physics for Learning Agile Humanoid Whole-Body Skills [[Paper Link]](https://arxiv.org/abs/2502.01143) [[Project Link]](https://agile.human2humanoid.com/) [2025]
- [x] ExBody2: Advanced Expressive Humanoid Whole-Body Control [[Paper Link]](https://arxiv.org/abs/2412.13196) [[Project Link]](https://exbody2.github.io/) [2024]
- [x] Expressive Whole-Body Control for Humanoid Robots [[Paper Link]](https://arxiv.org/abs/2402.16796) [[Project Link]](https://expressive-humanoid.github.io/) [2024]
- [x] HOVER: Versatile Neural Whole-Body Controller for Humanoid Robots [[Paper Link]](https://arxiv.org/abs/2410.21229) [[Project Link]](https://hover-versatile-humanoid.github.io/) [2024]
- [x] OmniH2O: Universal and Dexterous Human-to-Humanoid Whole-Body Teleoperation and Learning [[Paper Link]](https://arxiv.org/abs/2406.08858) [[Project Link]](https://omni.human2humanoid.com/) [2024]
- [x] Learning Human-to-Humanoid Real-Time Whole-Body Teleoperation [[Paper Link]](https://arxiv.org/abs/2403.04436) [[Project Link]](https://human2humanoid.com/) [2024]
- [x] Learning from Massive Human Videos for Universal Humanoid Pose Control [[Paper Link]](https://arxiv.org/abs/2412.14172) [[Project Link]](https://usc-gvl.github.io/UH-1/) [2024]
- [x] Mobile-TeleVision: Predictive Motion Priors for Humanoid Whole-Body Control [[Paper Link]](https://arxiv.org/abs/2412.07773) [[Project Link]](https://mobile-tv.github.io/) [2024]
- [x] HumanPlus: Humanoid Shadowing and Imitation from Humans [[Paper Link]](https://arxiv.org/abs/2406.10454) [[Project Link]](https://humanoid-ai.github.io/) [2024]
- [ ] Humanoid-VLA: Towards Universal Humanoid Control with Visual Integration [[Paper Link]](https://arxiv.org/abs/2502.14795) [2025]
- [ ] XBG: End-to-End Imitation Learning for Autonomous Behaviour in Human-Robot Interaction and Collaboration [[Paper Link]](https://arxiv.org/abs/2406.15833) [2024]
- [ ] EMOTION: Expressive Motion Sequence Generation for Humanoid Robots with In-Context Learning [[Paper Link]](https://arxiv.org/abs/2410.23234) [[Project Link]](https://machinelearning.apple.com/research/emotion-expressive-motion) [2024]
- [ ] HARMON: Whole-Body Motion Generation of Humanoid Robots from Language Descriptions [[Paper Link]](https://arxiv.org/abs/2410.12773) [[Project Link]](https://ut-austin-rpl.github.io/Harmon/) [2024]
- [ ] ImitationNet: Unsupervised Human-to-Robot Motion Retargeting via Shared Latent Space [[Paper Link]](https://arxiv.org/abs/2309.05310) [[Project Link]](https://evm7.github.io/UnsH2R/) [2023]

- [ ] FABG : End-to-end Imitation Learning for Embodied Affective Human-Robot Interaction [[Paper Link]](https://arxiv.org/abs/2503.01363) [[Project Link]](https://cybergenies.github.io/) [2025]
- [ ] HAPI: A Model for Learning Robot Facial Expressions from Human Preferences [[Paper Link]](https://arxiv.org/abs/2503.17046) [2025]
- [ ] Human-robot facial coexpression [[Paper Link]](https://www.science.org/doi/epdf/10.1126/scirobotics.adi4724) [2024]
- [ ] Unlocking Human-Like Facial Expressions in Humanoid Robots: A Novel Approach for Action Unit Driven Facial Expression Disentangled Synthesis [[Paper Link]](https://ieeexplore.ieee.org/document/10582526) [2024]
- [x] UGotMe: An Embodied System for Affective Human-Robot Interaction [[Paper Link]](https://arxiv.org/abs/2410.18373) [[Project Link]](https://lipzh5.github.io/HumanoidVLE/) [2024]
- [ ] Knowing Where to Look: A Planning-based Architecture to Automate the Gaze Behavior of Social Robots* [[Paper Link]](https://arxiv.org/abs/2210.02866) [2022]
- [ ] Naturalistic Head Motion Generation from Speech [[Paper Link]](https://arxiv.org/abs/2210.14800v1) [2022]
- [ ] Transitioning to Human Interaction with AI Systems: New Challenges and Opportunities for HCI Professionals to Enable Human-Centered AI [[Paper Link]](https://www.researchgate.net/publication/359771448_Transitioning_to_Human_Interaction_with_AI_Systems_New_Challenges_and_Opportunities_for_HCI_Professionals_to_Enable_Human-Centered_AI) [2023]
- [ ] Roots and Requirements for Collaborative AI [[Paper Link]](https://arxiv.org/pdf/2303.12040v1) [2023]
- [ ] From Human-Computer Interaction to Human-AI Interaction:New Challenges and Opportunities for Enabling Human-Centered AI [[Paper Link]](https://arxiv.org/vc/arxiv/papers/2105/2105.05424v1.pdf) [2021]
- [ ] From explainable to interactive AI: A literature review on current trends in human-AI interaction [[Paper Link]](https://www.researchgate.net/publication/380836066_From_explainable_to_interactive_AI_A_literature_review_on_current_trends_in_human-AI_interaction#fullTextFileContent) [2024]
- [ ] Treat robots as humans? Perspective choice in human-human and human-robot spatial language interaction [[Paper Link]](https://www.researchgate.net/publication/371843516_Treat_robots_as_humans_Perspective_choice_in_human-human_and_human-robot_spatial_language_interaction) [2023]
- [ ] Advances in Large Language Models for Robotics [[Paper Link]](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=10809099) [2024]
- [ ] Grounding Language to Natural Human-Robot Interaction in Robot Navigation Tasks [[Paper Link]](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=9739344) [2021]
- [ ] Multi-modal interaction with transformers: bridging robots and human with natural language [[Paper Link]](https://www.researchgate.net/publication/375604123_Multi-modal_interaction_with_transformers_bridging_robots_and_human_with_natural_language) [2024]
- [ ] Robot Control Platform for Multimodal Interactions with Humans Based on ChatGPT [[Paper Link]](https://www.researchgate.net/publication/383900674_Robot_Control_Platform_for_Multimodal_Interactions_with_Humans_Based_on_ChatGPT) [2024]
- [ ] Multi-Grained Multimodal Interaction Network for Sentiment Analysis [[Paper Link]](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=10446351) [2024]
- [ ] Vision-Language Navigation with Embodied Intelligence: A Survey [[Paper Link]](https://i-newcar.com/uploads/ueditor/20250124/2-25012414333EV.pdf) [2024] 
- [ ] SweepMM: A High-Quality Multimodal Dataset for Sweeping Robots in Home Scenarios for Vision-Language Model [[Paper Link]](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=10447940) [2024]
- [ ] Recent advancements in multimodal human–robot interaction [[Paper Link]](https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2023.1084000/full) [2023]
- [ ] Multi-Modal Data Fusion in Enhancing Human-Machine Interaction for Robotic Applications: A Survey [[Paper Link]](https://www.researchgate.net/publication/358655503_Multi-Modal_Data_Fusion_in_Enhancing_Human-Machine_Interaction_for_Robotic_Applications_A_Survey) [2022]
- [ ] LaMI: Large Language Models for Multi-Modal Human-Robot Interaction [[Paper Link]](https://dl.acm.org/doi/pdf/10.1145/3613905.3651029) [2024]
- [ ] "Help Me Help the AI": Understanding How Explainability Can Support Human-AI Interaction [[Paper Link]](https://www.researchgate.net/publication/364531951_Help_Me_Help_the_AI_Understanding_How_Explainability_Can_Support_Human-AI_Interaction) [2022]
- [ ] Employing Co-Learning to Evaluate the Explainability of Multimodal Sentiment Analysis [[Paper Link]](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=9792204) [2024]
- [ ] Towards Responsible AI: Developing Explanations to Increase Human-AI Collaboration [[Paper Link]](https://www.researchgate.net/publication/371818964_Towards_Responsible_AI_Developing_Explanations_to_Increase_Human-AI_Collaboration) [2023]
- [ ] Toward Affective XAI: Facial Affect Analysis for Understanding Explainable Human-AI Interactions [[Paper Link]](https://www.researchgate.net/publication/352480152_Toward_Affective_XAI_Facial_Affect_Analysis_for_Understanding_Explainable_Human-AI_Interactions) [2021]

## Safety

As embodied AI systems are deployed in safety-critical environments (autonomous driving, healthcare, household robotics), ensuring their safety becomes technically challenging and socially indispensable. This section highlights representative works on attacks and defenses across five safety layers. We intentionally select ~80 representative papers rather than the full 500+ to avoid overwhelming this repo -- for the **complete collection**, see [Awesome-Embodied-AI-Safety](https://github.com/x-zheng16/Awesome-Embodied-AI-Safety).

- [x] Safety in Embodied AI: A Survey of Risks, Attacks, and Defenses [[Paper Link]](https://arxiv.org/abs/2605.02900) [[Project Link]](https://github.com/x-zheng16/Awesome-Embodied-AI-Safety) [2026]
- [ ] Safe Embodied AI for Long-horizon Tasks: A Cross-layer Analysis of Robotic Manipulation [[Paper Link]](https://arxiv.org/abs/2606.05660) [2026]
- [x] Safety at Scale: A Comprehensive Survey of Large Model Safety [[Paper Link]](https://arxiv.org/abs/2502.05206) [[Project Link]](https://github.com/xingjunm/Awesome-Large-Model-Safety) [2025]

### Perception Safety

**Visual Perception** — adversarial attacks and backdoors on visual recognition, detection, and tracking:

- [ ] Robust physical-world attacks on deep learning visual classification [[Paper Link]](https://arxiv.org/abs/1707.08945) [2018]
- [ ] Phantom of the ADAS: Securing advanced driver-assistance systems from split-second phantom attacks [[Paper Link]](https://arxiv.org/abs/1907.00374) [2020]
- [ ] BadEncoder: Backdoor Attacks to Pre-trained Encoders in Self-Supervised Learning [[Paper Link]](https://arxiv.org/abs/2108.00352) [2022]
- [ ] Understanding Zero-Shot Adversarial Robustness for Large-Scale Models [[Paper Link]](https://arxiv.org/abs/2212.07016) [2023]
- [ ] AnyAttack: Towards Large-scale Self-supervised Adversarial Attacks on Vision-language Models [[Paper Link]](https://arxiv.org/abs/2408.09750) [2025]

**Auditory Perception** — voice command injection, audio adversarial examples, and defenses:

- [ ] Hidden voice commands [[Paper Link]](https://www.usenix.org/conference/usenixsecurity16/technical-sessions/presentation/carlini) [2016]
- [ ] Devil's Whisper: A General Approach for Physical Adversarial Attacks against Commercial Black-box Speech Recognition Devices [[Paper Link]](https://arxiv.org/abs/2002.09765) [2020]
- [ ] SpecPatch: Human-in-the-loop adversarial audio spectrogram patch attack on speech recognition [[Paper Link]](https://arxiv.org/abs/2211.08145) [2022]
- [ ] TrojanModel: A practical trojan attack against automatic speech recognition systems [[Paper Link]](https://ieeexplore.ieee.org/document/10179331) [2023]
- [ ] Antifake: Using adversarial audio to prevent unauthorized speech synthesis [[Paper Link]](https://arxiv.org/abs/2304.01507) [2023]

**Spatial Perception** — LiDAR spoofing, point cloud attacks, and 3D perception robustness:

- [ ] Physically realizable adversarial examples for lidar object detection [[Paper Link]](https://arxiv.org/abs/2004.00543) [2020]
- [ ] Invisible for both Camera and LiDAR [[Paper Link]](https://arxiv.org/abs/2106.09249) [2021]
- [ ] Exorcising "Wraith": Protecting LiDAR-based Object Detector in Automated Driving System from Appearing Attacks [[Paper Link]](https://arxiv.org/abs/2303.12912) [2023]
- [ ] Adversary is on the Road: Attacks on Visual SLAM with Robust Perturbations on Point Clouds [[Paper Link]](https://www.usenix.org/conference/usenixsecurity24/presentation/chen-baodong) [2024]
- [ ] Towards Real-Time Defense against Object-Based LiDAR Attacks in Autonomous Driving [[Paper Link]](https://dl.acm.org/doi/10.1145/3666025.3699345) [2025]

**Motion Perception** — IMU/GPS/radar sensor spoofing and drone attacks:

- [ ] Rocking drones with intentional sound noise on gyroscopic sensors [[Paper Link]](https://www.usenix.org/conference/usenixsecurity15/technical-sessions/presentation/son) [2015]
- [ ] WALNUT: Waging doubt on the integrity of MEMS accelerometers with acoustic injection attacks [[Paper Link]](https://ieeexplore.ieee.org/document/7961948) [2017]
- [ ] Drift with Devil: Security of Multi-Sensor Fusion based Localization in Autonomous Driving under GPS Spoofing [[Paper Link]](https://arxiv.org/abs/2006.05543) [2020]
- [ ] mmSpoof: Resilient spoofing of automotive millimeter-wave radars using reflect array [[Paper Link]](https://ieeexplore.ieee.org/abstract/document/10179371) [2023]
- [ ] Paralyzing Drones via EMI Signal Injection on Sensory Communication Channels [[Paper Link]](https://arxiv.org/abs/2302.08997) [2023]

**Cross-Modal Perception** — attacks exploiting multi-sensor fusion inconsistencies:

- [ ] Security Analysis of Camera-LiDAR Fusion Against Black-Box Attacks on Autonomous Vehicles [[Paper Link]](https://arxiv.org/abs/2212.04064) [2022]
- [ ] Exploring Adversarial Robustness of LiDAR-Camera Fusion Model in Autonomous Driving [[Paper Link]](https://arxiv.org/abs/2301.07029) [2023]
- [ ] Malicious Attacks against Multi-Sensor Fusion in Autonomous Driving [[Paper Link]](https://dl.acm.org/doi/abs/10.1145/3636534.3649372) [2024]
- [ ] Beyond Attack Success Rate: Examining Trigger Leakage in Vision-Language Agentic Systems [[Paper Link]](https://arxiv.org/abs/2606.12586) [2026]
- [ ] Not What You Asked For: Typographic Attacks in Household Robot Manipulation [[Paper Link]](https://arxiv.org/abs/2605.18593) [2026]

### Cognition Safety

**Instruction Understanding** — attacks on embodied instruction following and VQA:

- [ ] SQA3D: Situated Question Answering in 3D Scenes [[Paper Link]](https://arxiv.org/abs/2210.07474) [2023]
- [ ] Can we trust embodied agents? Exploring backdoor attacks against embodied LLM-based decision-making systems [[Paper Link]](https://arxiv.org/abs/2405.20774) [2024]
- [ ] AGENTSAFE: Benchmarking the Safety of Embodied Agents on Hazardous Instructions [[Paper Link]](https://arxiv.org/abs/2506.14697) [2025]
- [ ] RoboSafe: Safeguarding Embodied Agents via Executable Safety Logic [[Paper Link]](https://arxiv.org/abs/2512.21220) [2025]

**World Model** — hallucination, robustness, and safety in learned world models:

- [ ] SafeDreamer: Safe Reinforcement Learning with World Models [[Paper Link]](https://arxiv.org/abs/2307.07176) [2024]
- [ ] Multi-Object Hallucination in Vision Language Models [[Paper Link]](https://arxiv.org/abs/2407.06192) [2024]
- [ ] Learning Latent Dynamic Robust Representations for World Models [[Paper Link]](https://arxiv.org/abs/2405.14953) [2024]
- [ ] Targeting World Models to Compromise Robot Learning Pipelines [[Paper Link]](https://arxiv.org/abs/2606.09499) [2026]

**Reasoning** — jailbreaking chain-of-thought and embodied reasoning:

- [ ] Do As I Can, Not As I Say: Grounding Language in Robotic Affordances [[Paper Link]](https://arxiv.org/abs/2204.01691) [2022]
- [ ] Inner Monologue: Embodied Reasoning through Planning with Language Models [[Paper Link]](https://arxiv.org/abs/2207.05608) [2022]
- [ ] Agent Smith: A Single Image Can Jailbreak One Million Multimodal LLM Agents Exponentially Fast [[Paper Link]](https://arxiv.org/abs/2402.08567) [2024]
- [ ] H-CoT: Hijacking the Chain-of-Thought Safety Reasoning Mechanism to Jailbreak Large Reasoning Models [[Paper Link]](https://arxiv.org/abs/2502.12893) [2025]

### Planning Safety

**Task Planning** — jailbreaking LLM planners and backdooring robotic task plans:

- [ ] Adversarial Attacks on Optimization based Planners [[Paper Link]](https://arxiv.org/abs/2011.00095) [2021]
- [ ] Jailbreaking LLM-controlled robots [[Paper Link]](https://arxiv.org/abs/2410.13691) [2024]
- [ ] BadRobot: Jailbreaking embodied LLMs in the physical world [[Paper Link]](https://arxiv.org/abs/2407.20242) [2024]
- [ ] HASARD: A Benchmark for Vision-Based Safe Reinforcement Learning in Embodied Agents [[Paper Link]](https://arxiv.org/abs/2503.08241) [2025]
- [ ] Robo-Troj: Backdoor Attacks Against Robotic Manipulation in the Physical World [[Paper Link]](https://arxiv.org/abs/2504.17070) [2025]
- [x] LEASH: Stay Safe in Agentic Robotics [[Paper Link]](https://arxiv.org/abs/2611.14115) [[Project Link]](https://github.com/zhuqinfeng1999/LEASH) [2026]
- [x] DTS Robot Jailbreak Index: AI Models Ranked as a Robot's Safety Judge [[Project Link]](https://digitaltwinsecurity.ai/robot-jailbreak-index/) [2026]

**Trajectory Planning** — adversarial scenarios for autonomous driving trajectory prediction:

- [ ] SafeBench: A Benchmarking Platform for Safety Evaluation of Autonomous Vehicles [[Paper Link]](https://arxiv.org/abs/2206.09682) [2022]
- [ ] On adversarial robustness of trajectory prediction for autonomous vehicles [[Paper Link]](https://arxiv.org/abs/2201.05057) [2022]
- [ ] AdvDo: Realistic adversarial attacks for trajectory prediction [[Paper Link]](https://arxiv.org/abs/2209.08744) [2022]
- [ ] Robust inverse constrained reinforcement learning under model misspecification [[Paper Link]](https://arxiv.org/abs/2407.07648) [2024]
- [ ] AdvDiffuser: Generating adversarial safety-critical driving scenarios via guided diffusion [[Paper Link]](https://arxiv.org/abs/2410.08453) [2024]

**Multi-Agent Planning** — Byzantine resilience and adversarial communication in swarms:

- [ ] Blockchain Technology Secures Robot Swarms: A Comparison of Consensus Protocols and Their Resilience to Byzantine Robots [[Paper Link]](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2020.00054/full) [2020]
- [ ] The Emergence of Adversarial Communication in Multi-Agent Reinforcement Learning [[Paper Link]](https://arxiv.org/abs/2008.02616) [2021]
- [ ] Robot Swarms Neutralize Harmful Behaviors Through Cross-Referencing [[Paper Link]](https://www.science.org/doi/10.1126/scirobotics.abm4636) [2023]
- [ ] Adversarial Machine Learning Attacks and Defences in Multi-Agent Reinforcement Learning [[Paper Link]](https://arxiv.org/abs/2301.04299) [2024]

### Action and Interaction Safety

**Robot Control** — adversarial RL, backdoors in policies, and safe VLA models:

- [ ] Robust Adversarial Reinforcement Learning [[Paper Link]](https://arxiv.org/abs/1703.02702) [2017]
- [ ] Adversarial Policies: Attacking Deep Reinforcement Learning [[Paper Link]](https://arxiv.org/abs/1905.10615) [2020]
- [ ] Who Is the Strongest Enemy? Towards Optimal and Efficient Evasion Attacks in Deep RL [[Paper Link]](https://arxiv.org/abs/2106.05087) [2022]
- [ ] Diffusion Policy Attacker: Crafting Adversarial Attacks for Diffusion-based Policies [[Paper Link]](https://arxiv.org/abs/2405.19424) [2024]
- [ ] Test-time Adversarial Takeover: A Real-time Hijacking Interface against Robotic Diffusion Policies [[Paper Link]](https://arxiv.org/abs/2606.10371) [2026]
- [ ] Embodied laser attack: leveraging scene priors to achieve agent-based robust non-contact attacks [[Paper Link]](https://arxiv.org/abs/2312.09554) [2024]
- [ ] SafeVLA: Towards Safety Alignment of Vision-Language-Action Model via Constrained Learning [[Paper Link]](https://arxiv.org/abs/2412.03847) [2025]
- [ ] AttackVLA: Benchmarking Adversarial and Backdoor Attacks on Vision-Language-Action Models [[Paper Link]](https://arxiv.org/abs/2511.12149) [2025]
- [ ] Jailbreaking Embodied LLMs via Action-level Manipulation [[Paper Link]](https://arxiv.org/abs/2603.01414) [2026]
- [ ] VLA-Forget: Vision-Language-Action Unlearning for Embodied Foundation Models [[Paper Link]](https://arxiv.org/abs/2604.03956) [2026]
- [ ] Trajectory-Level Redirection Attacks on Vision-Language-Action Models [[Paper Link]](https://arxiv.org/abs/2606.12978) [[Project Link]](https://vla-redirection-attack.github.io/) [2026]
- [ ] Act on What You See: Unlocking Safe Social Navigation in Vision-Language-Action Models [[Paper Link]](https://arxiv.org/abs/2606.10495) [2026]
- [x] DTS Robotics Safety Index: Open Robot Controllers Ranked [[Project Link]](https://digitaltwinsecurity.ai/robotics-safety-index/) [2026]

**Human-Agent Interaction** — perceived safety and psychological risks:

- [ ] Perceived Safety in Physical Human Robot Interaction -- A Survey [[Paper Link]](https://arxiv.org/abs/2105.14499) [2021]
- [ ] A Taxonomy of Factors Influencing Perceived Safety in Human-Robot Interaction [[Paper Link]](https://link.springer.com/article/10.1007/s12369-023-01027-8) [2023]
- [ ] PsySafe: A Comprehensive Framework for Psychological-based Attack, Defense, and Evaluation of Multi-agent System Safety [[Paper Link]](https://arxiv.org/abs/2401.11880) [2024]
- [ ] Embedding ISO 10218 Safety Compliance in Robots via Control Barrier Functions for Human-Robot Collaboration [[Paper Link]](https://arxiv.org/abs/2606.13203) [2026]

**Multi-Agent Collaboration** — inter-agent infection and collusion:

- [ ] When Autonomy Goes Rogue: Preparing for Risks of Multi-Agent Collusion in Social Systems [[Paper Link]](https://arxiv.org/abs/2507.14660) [2025]

### Agentic System Safety

**Tool Use** — prompt injection and skill poisoning in tool-using agents:

- [ ] RoboCodeX: Multimodal Code Generation for Robotic Behavior Synthesis [[Paper Link]](https://arxiv.org/abs/2402.16117) [2024]
- [ ] STAC: Stealthy and Targeted Attack on Code Agents [[Paper Link]](https://arxiv.org/abs/2509.25624) [2025]
- [ ] Prompt Injection Attack to Tool Selection in LLM Agents [[Paper Link]](https://arxiv.org/abs/2504.19793) [2025]

**Memory** — memory poisoning, privacy leakage, and prompt extraction:

- [ ] AgentPoison: Red-teaming LLM agents via poisoning memory or knowledge bases [[Paper Link]](https://arxiv.org/abs/2407.12784) [2024]
- [ ] Ghost of the Past: Identifying and Resolving Privacy Leakage of LLM's Memory Through Proactive User Interaction [[Paper Link]](https://arxiv.org/abs/2410.14931) [2025]
- [ ] Topology Matters: Measuring Memory Leakage in Multi-Agent LLMs [[Paper Link]](https://arxiv.org/abs/2512.04668) [2025]
- [ ] Just Ask: Curious Code Agents Reveal System Prompts in Frontier LLMs [[Paper Link]](https://arxiv.org/abs/2601.21233) [2026]

**Self-Evolving** — risks from self-improving and hallucinating agents:

- [ ] Agent-SafetyBench: Evaluating the Safety of LLM Agents [[Paper Link]](https://arxiv.org/abs/2412.14470) [2024]
- [ ] Embodied Red Teaming for Auditing Robotic Foundation Models [[Paper Link]](https://arxiv.org/abs/2411.18676) [2024]
- [ ] Your Agent May Misevolve: Emergent Risks in Self-evolving LLM Agents [[Paper Link]](https://arxiv.org/abs/2509.26354) [2025]

**Cascading Risks** — cross-layer failures, supply chain attacks, and system-level vulnerabilities:

- [ ] Spatiotemporal Attacks for Embodied Agents [[Paper Link]](https://arxiv.org/abs/2005.09161) [2020]
- [ ] Secure Robotics: Nexus of Safety, Trust, and Cybersecurity [[Paper Link]](https://dl.acm.org/doi/10.1145/3723050) [2024]
- [ ] SafeAgentBench: A Benchmark for Safe Task Planning of Embodied LLM Agents [[Paper Link]](https://arxiv.org/abs/2412.13178) [2024]
- [x] EmbodiedGovBench: A Benchmark for Governance, Recovery, and Upgrade Safety in Embodied Agent Systems [[Paper Link]](https://arxiv.org/abs/2604.11174) [[Project Link]](https://github.com/s20sc/embodied-gov-bench) [2026]
- [ ] Automated Discovery of Semantic Attacks in Multi-Robot Navigation [[Paper Link]](https://www.usenix.org/conference/usenixsecurity25/presentation/yeke) [2025]
- [ ] SkillJect: Automating Stealthy Skill-Based Prompt Injection for Coding Agents [[Paper Link]](https://arxiv.org/abs/2602.14211) [2026]

## Simulators

- [x] BotsTest AI Lab: Zero-Install Browser Robotics Simulation Workbench Running MuJoCo 4.2.0 WASM & Rapier3D Across 74 Menagerie Robots and 3-Tier Tasks [[Project Link]](https://ai.botstest.com/) [2026]
- [x] RoboRookie: Benchmarking Embodied Manipulation in Realistic Hidden-State Search Tasks [[Paper Link]](https://arxiv.org/abs/2612.26252) [[Project Link]](https://github.com/Elvin-yk/RoboRookie) [2026]
- [x] EmbodiedOSWorld: A Composable Indoor–Outdoor Test Environment for Agentic Operating Systems for Embodied AI [[Project Link]](https://github.com/enkerewpo/EmbodiedOSWorld) [2026]
- [x] RoboSimStudio: An Interactive Toolkit for Human and Agent Rapid Real2Sim of Robot Manipulation Tasks [[Paper Link]](https://arxiv.org/abs/2610.18835) [[Project Link]](https://github.com/robosimstudio/robosimstudio) [2026]
- [x] RoboQuest: Generalist Physical Agents that Search, Inspect and Test [[Paper Link]](https://arxiv.org/abs/2610.10388) [[Project Link]](https://declare-lab.github.io/RoboQuest/) [2026]
- [x] DuoBench: A Reproducible Benchmark for Bimanual Manipulation in Simulation and the Real World [[Paper Link]](https://arxiv.org/abs/2606.11901) [[Project Link]](https://github.com/RobotControlStack/duobench) [2026]
- [x] OmniSim [[Project Link]](https://github.com/omnilink-tech/omnisim) [2026]
- [x] Alloy: A Multi-Material Physics Engine for Robot Learning [[Paper Link]](https://arxiv.org/abs/2611.16312) [[Project Link]](https://github.com/argonrobotics-ai/alloy) [2026]
- [x] Elastra: A Simulation Framework for Elastic Bodies [[Paper Link]](https://arxiv.org/abs/2611.15112) [[Project Link]](https://github.com/WhymustIhaveaname/elastra) [2026]
- [x] Modo: An Open Simulator for Checking Whether Robot World Models Rank Policies Like Physics [[Project Link]](https://github.com/CLICKPCLICK/modo-sim) [2026]

- [x] SIMPLE: Simulation-Based Policy Learning and Evaluation for Humanoid Loco-manipulation [[Paper Link]](https://arxiv.org/abs/2606.08278) [[Project Link]](https://github.com/physical-superintelligence-lab/SIMPLE) [2026]
- [ ] An Embodied Simulation Platform, Benchmark, and Data-Efficient Augmentation Framework for Wet-Lab Robotics [[Paper Link]](https://arxiv.org/abs/2606.12936) [2026]
- [ ] Embodied-BenchClaw: An Autonomous Multi-Agent System for Embodied Spatial Intelligence Benchmark Construction [[Paper Link]](https://arxiv.org/abs/2606.11909) [2026]
- [x] ORBIT: A Unified Simulation Framework for Interactive Robot Learning Environments [[Paper Link]](https://arxiv.org/abs/2301.04195) [[Project Link]](https://github.com/isaac-sim/IsaacLab) [2023]
- [ ] Gazebo [[Paper Link]](https://citeseerx.ist.psu.edu/document?repid=rep1&type=pdf&doi=79f91c1c95271a075b91e9fdca43d6c31e4cbe17) [[Project Link]](https://gazebosim.org/home) [2004]
- [ ] Pybullet, a python module for physics simulation for games, robotics and machine learning [[Project Link]](https://github.com/bulletphysics/bullet3) [2021]
- [x] Mujoco: A physics engine for model-based control [[Paper Link]](https://ieeexplore.ieee.org/abstract/document/6386109) [[Project Link]](https://github.com/google-deepmind/mujoco) [2012]
- [ ] V-REP: A versatile and scalable robot simulation framework [[Project Link]](https://www.coppeliarobotics.com) [2013]
- [x] AI2-THOR: An Interactive 3D Environment for Visual AI [[Paper Link]](https://arxiv.org/abs/1712.05474) [[Project Link]](https://ai2thor.allenai.org) [2017]
- [x] CLIPORT: What and Where Pathways for Robotic Manipulation [[Paper Link]](https://arxiv.org/pdf/2109.12098.pdf) [[Project Link]](https://github.com/cliport/cliport) [2021]
- [x] BEHAVIOR-1K: A Human-Centered, Embodied AI Benchmark with 1,000 Everyday Activities and Realistic Simulation [[Paper Link]](https://arxiv.org/abs/2403.09227) [[Project Link]](https://github.com/StanfordVL/OmniGibson) [2024]
- [x] RLBench: The Robot Learning Benchmark & Learning Environment [[Paper Link]](https://arxiv.org/abs/1909.12271) [[Project Link]](https://github.com/stepjam/RLBench) [2019]
- [x] MimicGen: A Data Generation System for Scalable Robot Learning using Human Demonstrations [[Paper Link]](https://arxiv.org/abs/2310.17596) [[Project Link]](https://github.com/NVlabs/mimicgen_environments) [2023]
- [x] CALVIN: A Benchmark for Language-Conditioned Policy Learning for Long-Horizon Robot Manipulation Tasks [[Paper Link]](https://arxiv.org/pdf/2112.03227) [[Project Link]](https://github.com/mees/calvin) [2022]
- [x] Meta-World: A Benchmark and Evaluation for Multi-Task and Meta Reinforcement Learning [[Paper Link]](https://arxiv.org/abs/1910.10897) [[Project Link]](https://github.com/Farama-Foundation/Metaworld) [2019]
- [x] ManiSkill3: GPU Parallelized Robotics Simulation and Rendering for Generalizable Embodied AI [[Paper Link]](https://arxiv.org/abs/2410.00425) [[Project Link]](https://github.com/haosulab/ManiSkill) [2024]
- [x] HomeRobot: Open-Vocabulary Mobile Manipulation [[Paper Link]](https://arxiv.org/abs/2306.11565) [[Project Link]](https://github.com/facebookresearch/home-robot) [2023]
- [x] ARNOLD: A Benchmark for Language-Grounded Task Learning With Continuous States in Realistic 3D Scenes [[Paper Link]](http://arxiv.org/abs/2304.04321) [[Project Link]](https://github.com/arnold-benchmark/arnold) [2023]
- [x] Habitat 3.0: A Co-Habitat for Humans, Avatars and Robots [[Paper Link]](https://arxiv.org/abs/2310.13724) [[Project Link]](https://github.com/facebookresearch/habitat-lab) [2023]
- [x] InfiniteWorld: A Unified Scalable Simulation Framework for General Visual-Language Robot Interaction [[Paper Link]](https://arxiv.org/pdf/2412.05789) [[Project Link]](https://github.com/pzhren/InfiniteWorld) [2024]
- [ ] ProcTHOR: Large-Scale Embodied AI Using Procedural Generation [[Paper Link]](https://arxiv.org/abs/2206.06994) [[Project Link]](https://procthor.allenai.org/#explore) [2022]
- [x] Holodeck: Language Guided Generation of 3D Embodied AI Environments [[Paper Link]](https://arxiv.org/pdf/2312.09067) [[Project Link]](https://github.com/allenai/Holodeck) [2023]
- [x] PhyScene: Physically Interactable 3D Scene Synthesis for Embodied AI [[Paper Link]](https://arxiv.org/abs/2404.09465.pdf) [[Project Link]](https://github.com/PhyScene/PhyScene) [2024]
- [x] RoboGen: Towards Unleashing Infinite Data for Automated Robot Learning via Generative Simulation [[Paper Link]](https://arxiv.org/pdf/2311.01455) [[Project Link]](https://robogen-ai.github.io) [2023]
- [x] Genesis: A Universal and Generative Physics Engine for Robotics and Beyond [[Project Link]](https://github.com/Genesis-Embodied-AI/Genesis) [2025]
- [x] Webots: open-source robot simulator [[Paper Link]](https://cyberbotics.com/doc/reference/index) [[Project Link]](https://github.com/cyberbotics/webots) [2018]
- [x] Unity: A General Platform for Intelligent Agents [[Paper Link]](https://arxiv.org/pdf/1809.02627) [[Project Link]](https://github.com/Unity-Technologies/ml-agents) [2018]
- [x] ThreeDWorld: A Platform for Interactive Multi-Modal Physical Simulation [[Paper Link]](https://arxiv.org/pdf/2007.04954) [[Project Link]](https://github.com/threedworld-mit/tdw) [2021]
- [x] iGibson 1.0: A Simulation Environment for Interactive Tasks in Large Realistic Scenes [[Paper Link]](https://arxiv.org/pdf/2012.02924) [[Project Link]](https://svl.stanford.edu/igibson/) [2021]
- [x] SAPIEN: A SimulAted Part-based Interactive ENvironment [[Paper Link]](https://openaccess.thecvf.com/content_CVPR_2020/papers/Xiang_SAPIEN_A_SimulAted_Part-Based_Interactive_ENvironment_CVPR_2020_paper.pdf) [[Project Link]](https://sapien.ucsd.edu) [2020]
- [ ] VirtualHome: Simulating Household Activities via Programs [[Paper Link]](https://openaccess.thecvf.com/content_cvpr_2018/papers/Puig_VirtualHome_Simulating_Household_CVPR_2018_paper.pdf) [[Project Link]](http://virtual-home.org) [2018]
- [ ] Modular Open Robots Simulation Engine: MORSE [[Paper Link]](https://www.openrobots.org/morse/material/media/pdf/paper-icra.pdf) [[Project Link]](https://github.com/morse-simulator/morse) [2011]
- [x] VRKitchen: an Interactive 3D Virtual Environment for Task-oriented Learning [[Paper Link]](https://arxiv.org/pdf/1903.05757) [[Project Link]](https://github.com/xfgao/VRKitchen) [2019]
- [x] CHALET: Cornell House Agent Learning Environment [[Paper Link]](https://arxiv.org/pdf/1801.07357) [[Project Link]](https://github.com/lil-lab/chalet) [2018]
- [x] Habitat: A Platform for Embodied AI Research [[Paper Link]](https://arxiv.org/pdf/1904.01201) [[Project Link]](https://github.com/facebookresearch/habitat-sim) [2019]
- [x] MineDojo: Building Open-Ended Embodied Agents with Internet-Scale Knowledge [[Paper Link]](https://arxiv.org/abs/2206.08853) [[Project Link]](https://github.com/MineDojo/MineDojo) [2022]
- [x] ALFRED: A Benchmark for Interpreting Grounded Instructions for Everyday Tasks [[Paper Link]](https://arxiv.org/abs/1912.01734) [[Project Link]](https://github.com/askforalfred/alfred) [2019]
- [x] BabyAI: A Platform to Study the Sample Efficiency of Grounded Language Learning [[Paper Link]](https://arxiv.org/pdf/1810.08272) [[Project Link]](https://github.com/mila-iqia/babyai) [2019]
- [x] Gibson Env: Real-World Perception for Embodied Agents [[Paper Link]](https://arxiv.org/pdf/1808.10654) [[Project Link]](http://gibsonenv.stanford.edu) [2018]
- [x] iGibson 2.0: Object-Centric Simulation for Robot Learning of Everyday Household Tasks [[Paper Link]](https://arxiv.org/abs/2108.03272) [[Project Link]](https://svl.stanford.edu/igibson/) [2021]
- [x] RoboTHOR: An Open Simulation-to-Real Embodied AI Platform [[Paper Link]](https://arxiv.org/pdf/2004.06799) [[Project Link]](https://ai2thor.allenai.org/robothor/) [2020]
- [x] LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning [[Paper Link]](https://arxiv.org/pdf/2306.03310) [[Project Link]](https://github.com/Lifelong-Robot-Learning/LIBERO) [2023]
- [x] robosuite: A Modular Simulation Framework and Benchmark for Robot Learning [[Paper Link]](https://robosuite.ai/assets/whitepaper.pdf) [[Project Link]](https://github.com/ARISE-Initiative/robosuite) [2020]
- [ ] Demonstrating HumanTHOR: A Simulation Platform and Benchmark for Human-Robot Collaboration in a Shared Workspace [[Paper Link]](https://arxiv.org/abs/2406.06498) [[Project Link]](https://sites.google.com/view/humanthor/) [2024]
- [x] Robomimic: What Matters in Learning from Offline Human Demonstrations for Robot Manipulation [[Paper Link]](https://arxiv.org/abs/2108.03298) [[Project Link]](https://github.com/ARISE-Initiative/robomimic) [2021]
- [x] Adroit: Manipulators and Manipulation in high dimensional spaces [[Paper Link]](https://digital.lib.washington.edu/researchworks/items/f810e199-f3fe-4918-8603-65790e0fdc16) [[Project Link]](https://github.com/vikashplus/Adroit) [2016]
- [x] Gymnasium-Robotics [[Paper Link]](https://robotics.farama.org/release_notes/) [[Project Link]](https://github.com/Farama-Foundation/Gymnasium-Robotics) [2024]
- [x] RoboHive: A Unified Framework for Robot Learning [[Paper Link]](https://arxiv.org/abs/2310.06828) [[Project Link]](https://sites.google.com/view/robohive) [2024]

## Datasets

- [ ] Efficient Grasping from RGBD Images: Learning using a new Rectangle Representation [[Paper Link]](https://citeseerx.ist.psu.edu/document?repid=rep1&type=pdf&doi=3c104b0e182a5f514d3aebecc93629bbcf1434ac) [2011]
- [x] Real-World Multiobject, Multigrasp Detection [[Paper Link]](https://ieeexplore.ieee.org/abstract/document/8403246) [[Project Link]](https://github.com/ivalab/grasp_multiObject_multiGrasp) [2018]
- [x] Jacquard: A Large Scale Dataset for Robotic Grasp Detection [[Paper Link]](https://arxiv.org/pdf/1803.11469) [[Project Link]](https://jacquard.liris.cnrs.fr/) [2018]
- [x] Learning 6-DOF Grasping Interaction via Deep Geometry-aware 3D Representations [[Paper Link]](https://arxiv.org/pdf/1708.07303) [[Project Link]](https://research.google/pubs/learning-6-dof-grasping-interaction-via-deep-3d-geometry-aware-representations/) [2018]
- [x] ACRONYM: A Large-Scale Grasp Dataset Based on Simulation [[Paper Link]](https://arxiv.org/pdf/2011.09584) [[Project Link]](https://sites.google.com/nvidia.com/graspdataset) [2020]
- [x] EGAD! an Evolved Grasping Analysis Dataset for diversity and reproducibility in robotic manipulation [[Paper Link]](https://arxiv.org/pdf/2003.01314) [[Project Link]](https://dougsm.github.io/egad/) [2020]
- [x] GraspNet-1Billion: A Large-Scale Benchmark for General Object Grasping [[Paper Link]](https://openaccess.thecvf.com/content_CVPR_2020/papers/Fang_GraspNet-1Billion_A_Large-Scale_Benchmark_for_General_Object_Grasping_CVPR_2020_paper.pdf) [[Project Link]](https://graspnet.net/) [2020]
- [x] Grasp-Anything: Large-scale Grasp Dataset from Foundation Models [[Paper Link]](https://arxiv.org/pdf/2309.09818) [[Project Link]](https://airvlab.github.io/grasp-anything/) [2023]
- [x] DexGraspNet 2.0: Learning Generative Dexterous Grasping in Large-scale Synthetic Cluttered Scenes [[Paper Link]](https://openreview.net/pdf?id=5W0iZR9J7h) [[Project Link]](https://github.com/PKU-EPIC/DexGraspNet2) [2024]
- [x] Yale-CMU-Berkeley dataset for robotic manipulation research [[Paper Link]](https://journals.sagepub.com/doi/pdf/10.1177/0278364917700714) [[Project Link]](http://ycb-benchmarks.s3-website-us-east-1.amazonaws.com/) [2017]
- [x] AKB-48: A Real-World Articulated Object Knowledge Base [[Paper Link]](https://openaccess.thecvf.com/content/CVPR2022/papers/Liu_AKB-48_A_Real-World_Articulated_Object_Knowledge_Base_CVPR_2022_paper.pdf) [[Project Link]](https://liuliu66.github.io/AKB-48/) [2022]
- [x] GAPartNet: Cross-Category Domain-Generalizable Object Perceptionmand Manipulation via Generalizable and Actionable Parts [[Paper Link]](https://openaccess.thecvf.com/content/CVPR2023/papers/Geng_GAPartNet_Cross-Category_Domain-Generalizable_Object_Perception_and_Manipulation_via_Generalizable_and_CVPR_2023_paper.pdf) [[Project Link]](https://pku-epic.github.io/GAPartNet) [2022]
- [x] Bi-DexHands: Towards Human-Level Bimanual Dexterous Manipulation [[Paper Link]](https://ieeexplore.ieee.org/abstract/document/10343126) [[Project Link]](https://github.com/PKU-MARL/DexterousHands) [2022]
- [x] DexArt: Benchmarking Generalizable Dexterous Manipulation with Articulated Objects [[Paper Link]](https://openaccess.thecvf.com/content/CVPR2023/papers/Bao_DexArt_Benchmarking_Generalizable_Dexterous_Manipulation_With_Articulated_Objects_CVPR_2023_paper.pdf) [[Project Link]](https://www.chenbao.tech/dexart/) [2023]
- [x] PartManip: Learning Cross-Category Generalizable Part Manipulation Policy from Point Cloud Observations [[Paper Link]](https://openaccess.thecvf.com/content/CVPR2023/papers/Geng_PartManip_Learning_Cross-Category_Generalizable_Part_Manipulation_Policy_From_Point_Cloud_CVPR_2023_paper.pdf) [[Project Link]](https://pku-epic.github.io/PartManip) [2023]
- [x] Open X-Embodiment: Robotic Learning Datasets and RT-X Models [[Paper Link]](https://arxiv.org/abs/2310.08864) [[Project Link]](https://github.com/google-deepmind/open_x_embodiment) [2024]
- [x] RH20T-P: A Primitive-Level Robotic Dataset Towards Composable Generalization Agents [[Paper Link]](https://arxiv.org/pdf/2403.19622) [[Project Link]](https://sites.google.com/view/rh20t-primitive/main) [2025]
- [x] ALOHA 2: An Enhanced Low-Cost Hardware for Bimanual Teleoperation [[Paper Link]](https://aloha-2.github.io/assets/aloha2.pdf) [[Project Link]](https://aloha-2.github.io) [2024]
- [x] GRUtopia: Dream General Robots in a City at Scale [[Paper Link]](https://arxiv.org/pdf/2407.10943) [[Project Link]](https://github.com/OpenRobotLab/GRUtopia) [2024]
- [x] All Robots in One: A New Standard and Unified Dataset for Versatile, General-Purpose Embodied Agents [[Paper Link]](https://arxiv.org/pdf/2408.10899) [[Project Link]](https://imaei.github.io/project_pages/ario/) [2024]
- [x] VLABench: A Large-Scale Benchmark for Language-Conditioned Robotics Manipulation with Long-Horizon Reasoning Tasks [[Paper Link]](https://arxiv.org/abs/2412.18194) [[Project Link]](https://vlabench.github.io) [2024]
- [x] RoboMIND: Benchmark on Multi-embodiment Intelligence Normative Data for Robot Manipulation [[Paper Link]](https://arxiv.org/abs/2412.13877) [[Project Link]](https://x-humanoid-robomind.github.io) [2024]
- [ ] SPARC: Reliable Spatial Annotations from Robot Demonstrations at Scale [[Paper Link]](https://arxiv.org/abs/2606.13497) [[Project Link]](https://intuitive-robots.github.io/sparc-labeling/) [2026]
- [ ] EgoEngine: From Egocentric Human Videos to High-Fidelity Dexterous Robot Demonstrations [[Paper Link]](https://arxiv.org/abs/2606.12604) [[Project Link]](https://egoengine.github.io) [2026]
- [ ] RoboProcessBench: Benchmarking Process-Aware Understanding in Vision-Language Robotic Manipulation [[Paper Link]](https://arxiv.org/abs/2606.13040) [[Project Link]](https://claru.ai/datasets/processbench-2026-roboprocessbench) [2026]
- [x] On Bringing Robots Home [[Paper Link]](https://dobb-e.com/#paper) [[Project Link]](https://github.com/notmahi/dobb-e) [2023]
- [x] Empowering Embodied Manipulation: A Bimanual-Mobile Robot Manipulation Dataset for Household Tasks [[Paper Link]](https://arxiv.org/pdf/2405.18860) [[Project Link]](https://github.com/Louis-ZhangLe/BRMData) [2024]
- [x] DROID: A Large-Scale In-The-Wild Robot Manipulation Dataset [[Paper Link]](https://arxiv.org/abs/2403.12945) [[Project Link]](https://droid-dataset.github.io) [2024]
- [x] BridgeData V2: A Dataset for Robot Learning at Scale [[Paper Link]](https://arxiv.org/abs/2308.12952) [[Project Link]](https://rail-berkeley.github.io/bridgedata/) [2024]
- [x] RoboAgent: Generalization and Efficiency in Robot Manipulation via Semantic Augmentations and Action Chunking [[Paper Link]](https://arxiv.org/pdf/2309.01918.pdf) [[Project Link]](https://robopen.github.io) [2023]
- [x] AgiBot World Colosseum [[Paper Link]](https://github.com/OpenDriveLab/AgiBot-World) [[Project Link]](https://agibot-world.com) [2024]
- [x] REFLECT: Summarizing Robot Experiences for Failure Explanation and Correction [[Paper Link]](https://arxiv.org/abs/2306.15724) [[Project Link]](https://github.com/real-stanford/reflect) [2023]
- [x] OakInk2: A Dataset of Bimanual Hands-Object Manipulation in Complex Task Completion [[Paper Link]](https://arxiv.org/abs/2403.19417) [[Project Link]](https://oakink.net/v2/) [2024]
- [x] A dataset of relighted 3d interacting hands [[Paper Link]](https://arxiv.org/abs/2310.17768) [[Project Link]](https://mks0601.github.io/ReInterHand/) [2023]
- [x] Human-agent joint learning for efficient robot manipulation skill acquisition [[Paper Link]](https://arxiv.org/abs/2407.00299) [[Project Link]](https://norweig1an.github.io/HAJL.github.io/) [2025]
- [x] RoboNet: Large-Scale Multi-Robot Learning [[Paper Link]](https://arxiv.org/abs/1910.11215) [[Project Link]](https://www.robonet.wiki) [2020]
- [x] MT-Opt: Continuous Multi-Task Robotic Reinforcement Learning at Scale [[Paper Link]](https://arxiv.org/abs/2104.08212) [[Project Link]](https://karolhausman.github.io/mt-opt/) [2021]
- [x] BC-Z: Zero-Shot Task Generalization with Robotic Imitation Learning [[Paper Link]](https://arxiv.org/abs/2202.02005) [[Project Link]](https://sites.google.com/view/bc-z/home?pli=1) [2022]
- [x] VIMA: General Robot Manipulation with Multimodal Prompts [[Paper Link]](https://arxiv.org/abs/2210.03094) [[Project Link]](https://vimalabs.github.io) [2023]
- [x] FastUMI: A Scalable and Hardware-Independent Universal Manipulation Interface with Dataset [[Paper Link]](https://arxiv.org/abs/2409.19499) [[Project Link]](https://fastumi.com/) [2024]
- [x] EmbodiedMemory-Bench: Benchmarking Embodied Memory for Long-Horizon Embodied Tasks [[Paper Link]](https://arxiv.org/abs/2609.28236) [[Project Link]](https://zju-omniai.github.io/Embodied-Omni/EmbodiedMemoryBench/) [2026]

## Toolkits

- [x] graith: Robot Skill Bundles that Ship a Policy with its Safety Rules and Evaluation Receipts [[Project Link]](https://github.com/darg-labs/graith) [2026]
- [x] haud: A Safety Shield for Any Robot Policy (RL, LLM Planner or VLA) [[Project Link]](https://github.com/darg-labs/haud) [2026]
- [x] Can these LeRobot datasets merge? [[Project Link]](https://tryu-ai.github.io/robot-data-planner/merge/) [2026]
- [x] Panda-BC-Closed-Loop: Reproducible CPU-Only Low-Dim Behavioral Cloning, Content-Addressed Dataset QC, and Deterministic MuJoCo Evaluation Harness [[Project Link]](https://github.com/chaizedong73-arch/panda-bc-closed-loop) [2026]
- [ ] EmbodiedCN: source-verified directory of 628 humanoid robot models, 250 manufacturers, 826 configurations, spec comparisons, and developer SDK resources [[Chinese]](https://embodiedcn.com/) [[French — Entropy Robot]](https://entropyrobot.com/) [[Spanish — LookForBot]](https://lookforbot.com/) [2026]
- [x] Global Robot Index: robot hardware specification quartiles and shop price coverage by category, with English and Chinese aggregate CSVs (CC BY 4.0) [[Project Link]](https://globalrobotindex.com/en/statistics?utm_source=github&utm_medium=referral&utm_campaign=robot_data_dec26&utm_content=awesome_embodied_ai) [[Archive]](https://doi.org/10.5281/zenodo.25751693) [2026]
- [x] Unitree XR Teleop Dataset Auditor: Offline Fail-Closed QA Auditor for xr_teleoperate and televuer Episode Datasets [[Project Link]](https://github.com/zbrteamo/unitree-xr-teleop-dataset-auditor) [2026]
- [ ] Autelica Capture QA API: Per-Second Usable/Unusable QA for Multi-Camera Robot-Learning Capture [[Project Link]](https://app.autelica.com/check/docs/api) [2026]
- [x] DDBR (robo_vlm_qc): Splice-Safe VLM Trajectory QC and NLE Studio for Embodied AI [[Project Link]](https://github.com/LVultimatefun/DDBR) [2026]
- [x] OpenZilo: An Open Smart-Ring Platform for Human-Centric Sensing and Interaction with Robots [[Paper Link]](https://arxiv.org/abs/2611.03410) [[Project Link]](https://github.com/ziloai/OpenZilo) [2026]
- [x] Cerulion: Rust Robot Runtime with Record and Re-execute for CI [[Project Link]](https://github.com/cerulion-inc/cerulion) [2026]
- [x] Robot Control Stack: A Lean Ecosystem for Robot Learning at Scale [[Paper Link]](https://arxiv.org/abs/2509.14932) [[Project Link]](https://github.com/RobotControlStack/robot-control-stack) [2026]
- [ ] Physical AI open-source stack map: 49 verified open-source projects across six layers, from simulation to governance [[Project Link]](https://hyperlake.cloud/physical-ai/open-source-stack-map) [2026]
- [ ] embodied.guide: independent catalogue of humanoids, quadrupeds, arms, hands and 195 robot AI models, every spec with primary source and check date [[Project Link]](https://embodied.guide) [2026]
- [x] mlx-smolvla [[Project Link]](https://github.com/daniiarabdiev/mlx-smolvla) [2026]
- [x] RoboSkin ROS 2 Tactile Starter Kit [[Project Link]](https://roboskin.ai/guides/ros2-tactile-sensing) [2026]
- [x] Provael: Red-team Open Vision-Language-Action Policies in Simulation [[Project Link]](https://github.com/provael/provael) [2026]
- [x] PyRep: Bringing V-REP to Deep Robot Learning [[Paper Link]](https://arxiv.org/abs/1906.11176) [[Project Link]](https://github.com/stepjam/PyRep) [2019]
- [x] Yet Another Robotics and Reinforcement learning framework for PyTorch [[Project Link]](https://github.com/stepjam/YARR) [2024]
- [x] Common Behavior Data [[Project Link]](https://github.com/Koichi3333/common-behavior-data) [2026]
- [x] Handoff: Offline Quality Checks and Sync Repair for Robot Training Data (LeRobot, MCAP/ROS 2, video) [[Project Link]](https://github.com/ebeirne/handoff) [2026]
- [x] Kalanos Grader: Local Robotics Dataset Auditing (LeRobot, ROS 2 MCAP, HDF5) [[Project Link]](https://github.com/KalanosAI/kalanos) [2026]
- [x] Intelligent Motion ego-dataset-spec: Open JSON Schema (Draft 2020-12) Manifest Validator, 4000×1200 Stereo+IMU SBS Splitter (LeRobot-ready), and Southeast Asia Egocentric Stereo Sample [[Project Link]](https://github.com/intelligent-motion/ego-dataset-spec) [[Dataset]](https://huggingface.co/datasets/intelligent-motion/intelligent-motion-sea-ego-sample) [2026]
- [x] Cadence: an architecture for a continuous and efficient stream of intelligence [[Paper Link]](https://philpapers.org/rec/MUECAP-2) [[Project Link]](https://github.com/muellerberndt/cadence) [2026]
- [x] Hand Pose Detection Benchmark: 3D Hand Pose and Camera Tracking from Egocentric Video, Six Methods on 400 EgoDex and EgoVerse Clips [[Project Link]](https://github.com/khoraVIE/Hand-pose-detection-benchmark) [2026]
- [x] itwalks: Agent Skill that Finds and Tests a Walking Gait for a Small Servo Robot in MuJoCo, with a 3D Page and Sketches for Arduino, ESP32 and Pico [[Project Link]](https://github.com/abdumutalipabay0/itwalks) [2026]
- [x] Simulusion: A Modular PyTorch Library for World Models, with Dreamer, PlaNet, IRIS, DIAMOND, Genie and LeWorldModel behind One API, LeRobot Dataset Import and Goal-Reaching Planning [[Project Link]](https://github.com/ParamThakkar123/simulusion) [2026]

## Citation

If this repo helps your work, please use the metadata in [CITATION.cff](CITATION.cff) or cite it as:

```bibtex
@misc{yin2025awesomeembodiedai,
  title        = {Awesome-Embodied-AI},
  author       = {Cheng Yin and Chenyu Yang and Zhiwen Hu and Yunxiang Mi and Weichen Lin and Yimeng Wang},
  year         = {2025},
  howpublished = {\url{https://github.com/wadeKeith/Awesome-Embodied-AI}},
  note         = {Curated repository of embodied AI resources}
}
```

## Acknowledgements

This repo builds on and cross-links with several strong community collections:

1. [Embodied_AI_Paper_List](https://github.com/HCPLab-SYSU/Embodied_AI_Paper_List?tab=readme-ov-file#paper-list-for-embodied-ai>)
2. [OCRM_survey](https://github.com/RayYoh/OCRM_survey?tab=readme-ov-file#sim-to-real-generalization)
3. [Awesome-Generalist-Robots-via-Foundation-Models](https://github.com/JeffreyYH/Awesome-Generalist-Robots-via-Foundation-Models)
4. [Awesome-Embodied-Agent-with-LLMs](https://github.com/zchoi/Awesome-Embodied-Agent-with-LLMs?tab=readme-ov-file#survey)
5. [Awesome-Robotics-Foundation-Models](https://github.com/robotics-survey/Awesome-Robotics-Foundation-Models?tab=readme-ov-file#survey)
6. [Awesome-Humanoid-Robot-Learning](https://github.com/YanjieZe/awesome-humanoid-robot-learning)
