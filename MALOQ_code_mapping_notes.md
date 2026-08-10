# MALOQ 논문 ↔ 코드 매핑 정리 (학습용)

> `maloq_code_mapping_guide.md`의 지시에 따라, 논문(MALOQ)에서 정리한 최적화 아이디어
> A1, A2, B1~B6를 실제 리포지토리(`/home/hyunju/repos/maloq`) 코드와 하나씩 대조한 결과.
> 각 개념마다 "논문 설명 vs 실제 구현"을 비교하고, 다른 점/추가 로직을 별도로 표시했다.

---

## Step 0. 리포지토리 구조 요약

```
src/maloq/
├── core/            # config
├── dataset_utils/   # 데이터셋 로딩/전처리 (ASE, nablaDFT, OMOL 등)
├── fock_utils/      # Fock 행렬 ↔ 라벨 변환, 도메인 분할(파티셔닝), 텐서 분해
│   ├── matrix2labels_kernels.py         → A1
│   ├── basis_transform_triton_backend.py→ (A1과 유사한 별개 로직, 아래 주의사항 참고)
│   ├── domain_decomp.py                 → B2, B5, B6 (파티션 생성 + 통신 패턴 정의)
│   ├── reorder.py                       → B6 (재귀 이분법 등 파티셔닝 알고리즘 본체)
│   ├── fock_targets_batched.py          → B5 (분자 단위 라벨 생성/재분배)
│   └── utils_tensor_decomp.py           → CG/Wigner-3j 기반 텐서 분해 (A1의 전처리 단계)
├── helm/            # 모델 백본 (eSCN/eSEN 계열)
│   ├── common/rotation.py               → A2의 PyTorch 참조 구현 (Wigner-D, Euler angle)
│   ├── triton_kernels/wigner_fused.py    → A2 (실제 Fused Triton 커널)
│   ├── nn/communication.py              → B1, B3, B4 (P2P 통신 + latency hiding + backward)
│   └── esen_block.py / esen_osh.py       → 위 요소들을 실제로 호출하는 message-passing 레이어
└── train_utils/
    ├── training_workflow.py             → B5 관련 설정 분기 (distribute_graphs, partition_type)
    └── utils_compute.py                 → B5 (molecule-wise 기본 분배: split_indices)
```

**중요 발견**: 가이드에서 A2 후보로 지목했던 `basis_transform_triton_backend.py`는 실제로는
Wigner-D 행렬을 "생성"하는 커널이 아니라, 이미 계산된 CG/Wigner-3j 기반 변환 행렬(`wms`)을
그룹화된 block-diagonal 행렬곱으로 "적용"하는 커널이었다. 진짜 A2(Euler angle → Wigner-D 생성,
`atan2`/`acos` 사용)는 `helm/triton_kernels/wigner_fused.py`에 있었다.

---

## 축 A. Operator Data Processing Acceleration

### A1. Matrix → Label 커스텀 커널

**파일**: [`src/maloq/fock_utils/matrix2labels_kernels.py`](src/maloq/fock_utils/matrix2labels_kernels.py)
전처리(orbital template 생성): [`src/maloq/fock_utils/utils_tensor_decomp.py`](src/maloq/fock_utils/utils_tensor_decomp.py) (`wigner_3j` 사용, L91-94)
연결부: [`src/maloq/fock_utils/fock_targets_batched.py:114-115`](src/maloq/fock_utils/fock_targets_batched.py)

| 논문 설명 | 실제 코드 |
|---|---|
| CG 계수 기반 텐서곱 변환 T | `e3nn.o3.wigner_3j`를 사용 (CG 계수와 (2l+1) 정규화 계수 차이만 있음, 코드 주석에 명시) |
| 커스텀 CUDA 커널 | **CuPy `RawKernel`**로 작성된 raw CUDA C++ 커널 (Triton 아님). `_multiple_matrix2label_fp32/fp64`, `_single_matrix2label_fp32/fp64`, 그리고 sparse 버전 `_single_matrix2label_fp32_sparse` 총 5종 존재 |
| thread 1개 = 1 orbital interaction block | **부분적으로 다름**: thread **block** 1개 = atom-pair block(1 edge 또는 diagonal=1 node)이 맞지만, 그 안에서 orbital-orbital 서브블록(s-p, d-d 등) 하나를 처리하는 단위는 thread 1개가 아니라 **warp(32 thread) 1개**다. (`warp_idx`로 서브블록을 나누고 `lane_idx`로 그 안의 원소를 나눔, L151-193) |
| thread block 1개 = 1 node/edge | 정확히 일치. `blockIdx.x` = atom-pair index (edge 또는 대각 원소=node self-interaction) |
| "orbital template" T(Z_i,Z_j) 사전 계산 | `get_orbital_template()` (L1232)이 `(row_slice, col_slice, output_slice)` 리스트를 원자번호쌍(`Z_i*100+Z_j`)별로 미리 만들어 캐시(`orbital_cache_*.pkl`)에 저장 |
| ~10^6 atoms/s | 코드에서 직접 확인 불가 (벤치마크 수치는 소스에 없음, 별도 실험 스크립트일 가능성) |

**추가로 논문에 없던 부분**:
- `forward` 플래그로 Matrix→Label과 Label→Matrix(역변환) 두 방향을 **하나의 커널**에서 처리 (분기만 다름).
- `SparseBlockMatrix`용 별도 sparse 커널 경로 (`cupy_single_matrix2label_sparse`) — Fock 행렬을 조밀하지 않은 블록 리스트로 다룰 때 사용, 논문 요약에는 언급 없음.
- 순수 Python/NumPy fallback (`numpy_single_matrix2label`, `multiple_matrix2label`) — 디버깅/검증용으로 존재, 성능 경로 아님.

---

### A2. Wigner-D 행렬 생성 Fused Triton 커널

**파일**: [`src/maloq/helm/triton_kernels/wigner_fused.py`](src/maloq/helm/triton_kernels/wigner_fused.py)
PyTorch 참조 구현: [`src/maloq/helm/common/rotation.py`](src/maloq/helm/common/rotation.py) (`eulers_to_wigner`, `wigner_D`, `_z_rot_mat`)
호출부: [`src/maloq/helm/esen_osh.py:287-289`](src/maloq/helm/esen_osh.py)

| 논문 설명 | 실제 코드 |
|---|---|
| e3nn 레퍼런스는 degree별로 따로 계산 | `rotation.py`의 `wigner_D()`가 이 방식 그대로 구현되어 있고, 이것이 "정답 비교용" 참조 구현으로 남아있음 |
| Euler angle(α,β,γ)부터 4×tl.dot까지 하나의 Triton 커널로 fusion | 정확히 일치. `wigner_fused_kernel_16`이 엣지 벡터로부터 각도를 계산한 뒤(L228-247), `_compute_wigner_block_16` 내부에서 `Xa@J → @Xb → @J → @Xc` 순서로 **정확히 4번의 `tl.dot`** 수행(L198-201) |
| 스칼라 각도 계산(atan2/acos) | `libdevice.atan2(x, z)`, `libdevice.acos(y)` 사용 (L240-241). **γ(감마)는 각도 계산이 아니라 `tl.rand`로 매 호출마다 무작위 샘플링**됨(L242) — eSCN 계열 모델에서 로컬 프레임의 z축 회전 자유도가 등변성(equivariance)에 영향을 주지 않기 때문에 임의로 고정하는 기법으로 보임. 논문 요약에는 이 디테일이 없음 |
| L-block을 16×16(L=8은 32×32) 타일로 packing | 정확히 일치. `_compute_groups()`가 lmax별로 그룹을 짜는데, 특히 **lmax=7일 때 `[0,7],[1,6],[2,5],[3,4]` 페어링으로 16×16을 낭비 없이(zero waste) 채우는** 최적화가 주석과 코드에 명시되어 있음(L10, L44-46) |
| tensor core 활용 | `tl.dot(..., allow_tf32=False)` — TF32는 명시적으로 끔 (정밀도 우선, tensor core 자체는 사용) |

**추가로 논문에 없던 부분**:
- 결과를 캐싱하는 `_CACHE` 딕셔너리(`_build_group_meta`)로 그룹/구조 메타데이터를 lmax·device별로 한 번만 생성.
- `extract_euler_angles()` / `_extract_eulers_kernel` — 커널 내부에서 계산되는 각도를 테스트 목적으로 추출할 수 있는 별도 디버그 경로.

---

## 축 B. Graph-Level Distribution

### B1. 통신 최적화 (P2P, torch.distributed 기반)

**파일**: [`src/maloq/helm/nn/communication.py`](src/maloq/helm/nn/communication.py)

| 논문 설명 | 실제 코드 |
|---|---|
| NCCL 기반 P2P (send/recv) | **레거시 구현이 주석으로 남아있음**(L26-106): CuPy + `cupyx.distributed.NCCLBackend`로 직접 NCCL `comm.send`/`comm.recv` 호출. 현재 활성 구현(`exchange_nodes`, `ExchangeNodes.forward`)은 **`torch.distributed`의 `dist.isend`/`dist.irecv` + `dist.batch_isend_irecv`**로 대체됨(L144-176) — 내부적으로는 여전히 NCCL 백엔드를 쓰지만 인터페이스가 바뀜 |
| Collective 아님, point-to-point만 사용 | 일치. `all_gather`/`all_reduce` 등 collective 없음. `dist.P2POp`을 리스트로 모아 `batch_isend_irecv` 한 번에 실행(이게 논문에서 말한 `nccl.groupStart()`~`groupEnd()`의 torch 대응) |
| 이웃 rank별 send buffer 생성 후 전송 | 일치. `nodes_to_send`/`indices_to_send` 딕셔너리(rank별)로 관리, `domain_decomp.py`의 `init_comm_pattern_expand()`에서 미리 계산됨 |

### B2. Target-nodes-own-edges 정책

**파일**: [`src/maloq/fock_utils/domain_decomp.py:49-73`](src/maloq/fock_utils/domain_decomp.py)

| 논문 설명 | 실제 코드 |
|---|---|
| edge e_ij의 소유권은 target node j가 속한 local rank | 정확히 일치. `is_own_edge = np.isin(structure.edge_matrix[1], self.local_node_indices)` (L50) — `edge_matrix[1]`이 dst(target) 노드 |
| edge update 단계에서 추가 통신 불필요 (node update용 데이터 재사용) | 일치하되 구조가 명확: `expand_edge_0`(src 노드 gather용), `expand_edge_1`(dst 노드 gather용)이 edge 표현 계산에 필요한 통신을 만들고, `reduce_edge`(L73, `init_comm_pattern_reduce`)는 **dst가 이미 local이므로 통신 없이** 바로 로컬 인덱싱만으로 aggregation 가능 (`is_local`/`local_indices`만 존재, 별도 recv 로직 없음) |

### B3. 통신 latency hiding (overlap)

**파일**: [`src/maloq/helm/nn/communication.py`](src/maloq/helm/nn/communication.py)

| 논문 설명 | 실제 코드 |
|---|---|
| async 통신과 로컬 연산을 오버랩 | 부분 일치. `exchange_nodes()`(추론용, non-autograd)에서는 `dist.batch_isend_irecv()` 호출 직후 `.wait()` 전에 `edge_embeddings[is_local] = ...` 로컬 슬롯 채우기를 수행(L170-176) → 통신 진행 중 로컬 연산 실행이라는 논문 설명과 일치 |
| 로컬/리모트 노드 리스트를 미리 분리해 메모리 연속 배치 | 일치. `domain_decomp.py`의 `init_comm_pattern_expand()`가 `is_local`/`is_remote` 마스크와 `local_indices_torch`/`remote_indices_torch`를 미리 계산해둠 |
| **차이점**: 학습에 실제로 쓰이는 `ExchangeNodes.forward`(autograd 버전, L192-277)에는 통신 시작 **전에** `torch.cuda.synchronize()` + `dist.barrier()`가 들어가 있음(L228-229). 주석: *"이 barrier가 없으면 forward pass 시간이 매우 불안정해짐"* — 즉 오버랩을 일부 희생해서라도 rank 간 타이밍을 맞추는 실용적 트레이드오프가 존재. 논문 요약은 이 트레이드오프를 언급하지 않음 |

### B4. Backward pass 커스텀 통신 (custom autograd)

**파일**: [`src/maloq/helm/nn/communication.py:190-340`](src/maloq/helm/nn/communication.py) (`class ExchangeNodes(torch.autograd.Function)`)

| 논문 설명 | 실제 코드 |
|---|---|
| forward의 통신 방향을 반대로 실행하는 backward | 정확히 일치. forward에서 **받은(remote) 노드**는 backward에서 그 gradient를 **보내고**(L306-325, "SEND: 받은 노드의 gradient"), forward에서 **보낸(local→다른 rank) 노드**는 backward에서 그 gradient를 **받는다**(L298-304, "RECV: 보낸 노드의 gradient"). 정확히 방향이 반전됨 |
| `torch.autograd.Function` 서브클래스, `forward`/`backward` 명시적 구현 | 일치. `forward`는 통신 딕셔너리를 `ctx`에 저장하고, `backward`는 그것으로 gradient용 send/recv 쌍을 재구성 |

---

## B5. 분자 데이터셋(배치) 파티셔닝

**관련 파일**: [`src/maloq/train_utils/utils_compute.py:98-132`](src/maloq/train_utils/utils_compute.py) (`split_indices`), [`src/maloq/fock_utils/fock_targets_batched.py:81,174`](src/maloq/fock_utils/fock_targets_batched.py), [`src/maloq/fock_utils/domain_decomp.py:97-225`](src/maloq/fock_utils/domain_decomp.py) (`partition_graph_nodes`)

**가장 중요한 발견**: 논문 요약에서 B5(분자 배치 파티셔닝)와 B6(대형 그래프 파티셔닝)을 별개 아이디어로 정리했지만,
**실제 코드에서는 이 둘이 같은 메커니즘을 공유**한다.

- **분산 없음 / molecule-wise (기본값)**: `distribute_graphs=False`일 때 `partition_type`은 강제로 `"linear"`로 고정됨(`fock_targets_batched.py:81`). 분자(그래프) 리스트 자체를 랭크별로 균등하게 나누는 것은 `utils_compute.split_indices()` — 단순히 `total_num_idx // world_size`로 나눠 시작/끝 인덱스를 반환하는 함수. 이게 "molecule-wise" 분배에 해당.
- **atom-wise / edge-wise / metis 등**: `distribute_graphs=True`일 때만 활성화되며, 여러 분자를 하나의 큰 병합 그래프(`MergedStructure`)로 합친 뒤 `Domain_Decomp.partition_graph_nodes()`(B6과 동일 함수, `domain_decomp.py:97`)로 분할한다. 즉 코드 상에서 B5의 "atom-wise/edge-wise/metis" 옵션은 **B6과 동일한 `partition_type` 문자열**(`'linear-atomwise'`, `'linear-edgewise'`, `'metis'`, `'random'`, `'worstcase'`, `'low_nn'`, `'surface_volume'`, `'approx_neighbors'`, `'longest_dim'` 등)로 지정된다.
- `fock_targets_batched.py:174`의 주석 *"Multiple graphs in the dataset, doing molecule-wise load followed by label re-distribution..."*가 이 흐름을 요약: 먼저 molecule-wise로 로드한 뒤, 필요하면 위 파티션 방법으로 노드/엣지를 재분배.

| 논문 설명 | 실제 코드 |
|---|---|
| Molecule-wise | `split_indices()` (단순 분자 개수 균등 분할, 랭크간 재분배 없음) |
| Atom-wise (원소 수 균등) | `domain_decomp.py:103-129`의 `partition_type == 'linear-atomwise'` — "복잡한 파티셔닝 없는 baseline" 이라는 주석 존재 |
| Edge-wise (원소 수 아닌, edge 수 균등) | `domain_decomp.py:130-176`의 `partition_type == 'linear-edgewise'` — 원자 degree 누적합으로 edge 수가 균등해지는 분할점을 찾음 (`cumulative_edges`, `edges_per_rank`) |
| Metis | `partition_type` 나머지 분기 → `reorder.parition_wrapper(..., method='metis')` → `partition_metis()`가 `pymetis.part_graph` 호출 (`reorder.py:1039-1062`) |
| forward 30%↓, backward 50%↓ (Edge-wise) | 코드에서 직접 확인 불가 (벤치마크 수치, 소스에는 없음) |

---

## B6. 대형 재료 그래프 파티셔닝 (Modified Recursive Bisection 포함)

**핵심 파일**: [`src/maloq/fock_utils/reorder.py`](src/maloq/fock_utils/reorder.py)
디스패처: `parition_wrapper()` (L1209-1358)

논문은 3종(Edge-wise / Metis / Modified RB)을 언급했지만, 실제 `parition_wrapper`는 그보다 훨씬 많은
방법을 지원한다: `'local_optimal'`, `'bruteforce'`, `'surface_volume'`, `'approx_neighbors'`,
`'low_nn'`, `'longest_dim'`, `'metis'`, `'worstcase'` (docstring L1249-1268).

| 논문 설명 | 실제 코드 |
|---|---|
| Edge-wise (x좌표 정렬) | `domain_decomp.py`의 `'linear-edgewise'` (B5와 동일 함수, 좌표 정렬이 아니라 **atom index 순서 + degree 누적합** 기준. "x좌표 정렬"이라는 표현은 코드와 정확히 일치하지 않음 — 실제로는 원자 인덱스 순서를 그대로 사용하고 좌표를 직접 정렬하진 않음. 좌표 기반 정렬/절단은 오히려 RB 계열 함수들이 담당) |
| Metis | `partition_metis()` (`reorder.py:1039`), `pymetis.part_graph` 호출 |
| **Modified Recursive Bisection** | `partition_surface_volume()` (`reorder.py:239-335`) — 논문 설명과 **가장 정밀하게 일치하는 함수**. 상세 대조는 아래 표 |

### Modified Recursive Bisection 상세 대조

**함수**: `partition_surface_volume()` + 헬퍼 `get_surface_volume()`, `get_cut_position()` (`reorder.py:190-335`)

| 논문 설명 | 실제 코드 |
|---|---|
| 매 단계마다 "이후 파티션 표면적이 최소가 되는 축" 선택 (r_cut, 3D periodicity 고려) | 정확히 일치. `partition_surface_volume()`이 3개 축 각각에 대해 절단 후 `get_surface_volume()`(표면+edge+corner 항, `rcut` 반영, `is_periodic` 반영)을 계산하고 `np.argmin(surface_volume)`으로 최소 표면적 축을 선택(L293-308) |
| 절단 기준은 부피/원자수가 아니라 node degree(edge 수 proxy)로 균형 | 정확히 일치. `get_cut_position()`이 `atom_degree`의 **누적합(cumsum)이 전체의 절반이 되는 지점**을 절단 위치로 선택(L170-181). `atom_degree`는 `parition_wrapper()`에서 `adj_matrix.tocsr().getnnz(axis=1)`로 계산 — 정확히 "인접 행렬의 nonzero 개수 = 노드 degree" |
| PBC(주기적 경계조건) 고려 | 일치. `get_cut_position()`에 `origin` 파라미터로 좌표를 unwrap하는 로직 있음(L162-165), `get_surface_volume()`도 `periodicity` 인자로 방향별 표면적 계산을 다르게 함(L218-234, 주기적인 방향은 표면 비용 0) |
| 재귀 구조(2^n 단위 분할) | 일치. `partition_surface_volume()`이 자기 자신을 좌/우 파티션에 대해 재귀 호출(L316-335), `levels` 파라미터만큼 재귀 깊이 조절 → `2^levels`개 파티션 생성 |

**논문에 없던 추가 변형들**:
- `partition_approx_neighbors()`: surface_volume과 유사하지만 실제 표면적 대신 "근사 이웃 수"(`get_neighbors()`)로 비용을 추정하는 더 가벼운 버전.
- `partition_local_optimal()` / `partition_bruteforce()`: 트리의 각 결정을 로컬 최적 또는 전체 탐색으로 고르는 실험적 버전 (`criterion='num_neighbors'` 또는 `'comm_volume'` 선택 가능).
- `partition_worstcase()`: 의도적으로 통신량을 최대화하는 "최악의 경우" 파티션 — ablation/벤치마크 비교용으로 보임, 논문 요약에는 없음.

---

## 종합 요약 표

| # | 개념 | 실제 파일 | 논문과 일치도 |
|---|---|---|---|
| A1 | Matrix↔Label 커스텀 커널 | `fock_utils/matrix2labels_kernels.py` | 대체로 일치, "thread=1 orbital block"만 실제로는 "warp=1 orbital block" |
| A2 | Wigner-D Fused Triton 커널 | `helm/triton_kernels/wigner_fused.py` (가이드가 지목한 파일은 오답) | 매우 정확히 일치 (γ 랜덤 샘플링은 논문 요약에 없던 디테일) |
| B1 | P2P 통신 | `helm/nn/communication.py` | 일치하나 백엔드가 raw NCCL/CuPy → `torch.distributed` P2POp으로 교체됨 (레거시 코드 주석으로 남음) |
| B2 | Target-nodes-own-edges | `fock_utils/domain_decomp.py` | 정확히 일치 |
| B3 | Latency hiding | `helm/nn/communication.py` | 추론 경로는 일치, 학습 경로(`ExchangeNodes.forward`)는 안정성을 위해 barrier 추가 → 오버랩 일부 희생 |
| B4 | Backward 커스텀 통신 | `helm/nn/communication.py` (`ExchangeNodes`) | 정확히 일치 |
| B5 | 분자 데이터셋 파티셔닝 | `train_utils/utils_compute.py` + `fock_utils/domain_decomp.py` (B6과 동일 함수 재사용) | 개념은 있으나 "4종 옵션"이 아니라 B6의 파티션 방법을 그대로 재사용하는 구조 |
| B6 | 대형 그래프 파티셔닝 | `fock_utils/reorder.py` | Modified RB(`partition_surface_volume`)는 매우 정확히 일치. 다만 실제로는 3종이 아니라 8종 이상의 방법 존재 |

---

## GCP 프레임워크와의 유사점 (참고)

- **B1 (P2P 통신)** ↔ GCP의 Dense Ring/Spatial Halo와 유사한 역할 (필요한 노드만 주고받는 것).
- **B2 (target-nodes-own-edges)** ↔ GCP의 `edge_policy`와 유사한 역할 — 어떤 랭크가 edge 계산을 책임지는지 결정.
- **B6 (Modified RB)** ↔ GCP에는 직접 대응되는 min-cut/RB 파티셔닝이 없었다면, 이 부분은 MALOQ 고유 기여로 보는 것이 타당.

(이 부분은 시간 관계상 깊게 대조하지 못했음 — 필요하면 GCP 코드와 나란히 놓고 다시 비교 요청 가능.)
