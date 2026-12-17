# `social_mppi_critics` — Críticos Sociais Espaço-Temporais e *Social Momentum* para o Nav2 MPPI

Pacote C++17 de plugins de função de custo (*critics* via `pluginlib`) para o controlador [`nav2_mppi_controller`](https://docs.nav2.org/configuration/packages/configuring-mppic.html) (ROS 2 Humble), projetado para **navegação socialmente consciente em tempo real** ($\ge 20\text{ Hz}$ em CPU) sobre trajetórias amostradas estocasticamente.

O pacote implementa o plugin `mppi::critics::SocialPeopleCritic`, que atua como elo preditivo espaço-temporal entre a camada de percepção multi-modal [`social_perception`](../social_perception/README.md) (tópico `/people`), a representação espacial instantânea do mapa de custos [`nav2_proxemic_layer`](../nav2_proxemic_layer/README.md) e o otimizador de controle preditivo **MPPI** (*Model Predictive Path Integral*, Williams et al., 2017; Macenski et al., 2023).

Principais capacidades técnicas implementadas:
1. **Avaliação Espaço-Temporal Vetorizada (`xtensor` + `xsimd`)**: projeta as posições futuras dos pedestres $\mathbf{p}_i(t) = \mathbf{p}_{i,0} + \mathbf{v}_i\,\min(t, T_{\max})$ sincronizadas exatamente com os passos de integração do MPPI, avaliando $1500 \times 56$ pontos de trajetória em poucos milissegundos via SIMD e pré-alocação de buffers (`xt::noalias`).
2. **Suporte Configurável ao Footprint Poligonal Local (`consider_footprint`)**: modela exatamente a geometria assimétrica do robô (ex.: `slinky_pro`, $x \in [-0.37, +0.13]\text{ m}$, $y \in [-0.21, +0.21]\text{ m}$) com caminho rápido analítico $O(1)$ vetorizado para footprints retangulares e *fallback* exato por arestas + *ray-casting* para polígonos arbitrários (além de modo circular configurável).
3. **Campo Proxêmico Assimétrico (*Dual-Gaussian*) + Zona Íntima Severa**: combina uma zona pessoal contínua alongada à frente de pedestres em caminhada (proporcional à velocidade $\|\mathbf{v}_i\|_2$) com uma barreira severa e monotonicamente crescente dentro do raio íntimo de Hall ($R_{\text{int}} = 0.45\text{ m}$).
4. **Termo Opcional de *Social Momentum* (SM)**: incorpora o conceito de momento angular par-a-par (Mavrogiannis et al., 2018; 2022) para gerar trajetórias **legíveis** que preservam e reforçam o lado de passagem estabelecido, com penalização de inversões de sinal, desempate por lado dominante em encontros frontais ambíguos e chave dinâmica `enable_social_momentum` para experimentos A/B com custo zero de CPU quando desligado.
5. **Introspecção ROS 2 Completa e Debug Visual no RViz**: todos os parâmetros possuem `rcl_interfaces::msg::ParameterDescriptor` (visíveis via `ros2 param describe`), suporte a atualização dinâmica em execução (`ros2 param set`) e dois tópicos opcionais de `visualization_msgs/msg/MarkerArray` (predições/zonas íntimas e arcos curvados de *Social Momentum* limitados a $10\text{ Hz}$).

---

## Sumário

1. [Arquitetura na Stack de Navegação Social](#1-arquitetura-na-stack-de-navegação-social)
2. [Fundamentação Matemática e Algorítmica](#2-fundamentação-matemática-e-algorítmica)
   - [2.1 Ingestão de `/people`, Transformação TF2 e Sincronização Temporal](#21-ingestão-de-people-transformação-tf2-e-sincronização-temporal)
   - [2.2 Geometria Exata do Robô (`consider_footprint` vs. Circular)](#22-geometria-exata-do-robô-consider_footprint-vs-circular)
   - [2.3 Termo 1 — Zona Pessoal Assimétrica (*Dual-Gaussian*) e Zona Íntima Severa](#23-termo-1--zona-pessoal-assimétrica-dual-gaussian-e-zona-íntima-severa)
   - [2.4 Termo 2 — *Social Momentum* (Legibilidade e Consistência do Lado de Passagem)](#24-termo-2--social-momentum-legibilidade-e-consistência-do-lado-de-passagem)
   - [2.5 Otimizações de Desempenho em Tempo Real (`xtensor` / SIMD)](#25-otimizações-de-desempenho-em-tempo-real-xtensor--simd)
3. [Integração na Stack Nav2 e Tópicos ROS 2](#3-integração-na-stack-nav2-e-tópicos-ros-2)
   - [3.1 Papel Complementar com `nav2_proxemic_layer` e Demais Critics do MPPI](#31-papel-complementar-com-nav2_proxemic_layer-e-demais-critics-do-mppi)
   - [3.2 Configuração de Referência (`navigation.yaml`)](#32-configuração-de-referência-navigationyaml)
   - [3.3 Tópicos ROS 2 e Visualização de Debug no RViz](#33-tópicos-ros-2-e-visualização-de-debug-no-rviz)
4. [Referência Completa de Parâmetros](#4-referência-completa-de-parâmetros)
5. [Compilação, Testes Unitários e Benchmarks](#5-compilação-testes-unitários-e-benchmarks)
6. [Guia Prático de Tuning e Protocolo de Experimentos A/B](#6-guia-prático-de-tuning-e-protocolo-de-experimentos-ab)
7. [Referências Bibliográficas](#7-referências-bibliográficas)

---

## 1. Arquitetura na Stack de Navegação Social

Na arquitetura completa de navegação social embarcada no robô `slinky_pro`, a percepção de pedestres ocorre no pacote [`social_perception`](../social_perception/README.md), que publica pistas filtradas por SR-EKF + MHT no tópico `/people` (`people_msgs/msg/People`). A partir desse tópico, a resposta social do robô é decomposta em dois níveis complementares dentro do Nav2:

1. **Nível Espacial Instantâneo (`local_costmap` + `nav2_proxemic_layer`)**: carimba no instante atual ($t = 0$) as zonas proxêmicas individuais e as zonas coletivas de grupos conversacionais (*O-Space* e *p-Space* de Kendon), consumidas pelo planejador e pelo `CostCritic`.
2. **Nível Espaço-Temporal Preditivo e de Legibilidade (`controller_server` + `SocialPeopleCritic`)**: avalia diretamente todas as $K = 1500$ trajetórias candidatas do `MPPIController` ao longo do horizonte futuro $t \in (0, T]$ contra o movimento previsto dos pedestres, aplicando simultaneamente repulsão proxêmica/íntima consciente do *footprint* e o termo de *Social Momentum*.

```mermaid
flowchart TD
  subgraph Percepcao["Percepção Social (social_perception)"]
    TRACK["pedestrian_tracker_node<br/>(SR-EKF + MHT + PointClusterLocker)"]
  end

  subgraph Costmap["Local Costmap2D (frame: odom)"]
    OBS["ObstacleLayer + STVL + InflationLayer<br/>(Obstáculos estáticos e 3D)"]
    PROX["nav2_proxemic_layer::ProxemicLayer<br/>(Proxêmica t=0 + O-Space / p-Space)"]
  end

  subgraph Controller["controller_server (FollowPath)"]
    SHIM["RotationShimController<br/>(Alinhamento inicial e yaw final)"]
    MPPI["nav2_mppi_controller::MPPIController<br/>(batch_size=1500, time_steps=56, dt=0.05s)"]

    subgraph Critics["Pipeline de Critics (CriticManager)"]
      C_STD["Critics Padrão:<br/>Constraint, Cost, Goal, GoalAngle,<br/>PathAlign, PathFollow, PathAngle, PreferForward"]

      subgraph SPC["mppi::critics::SocialPeopleCritic (social_mppi_critics)"]
        SUB["Callback /people (SensorDataQoS + mutex)<br/>+ TF2 pos &amp; rot(vel) -> odom"]
        T1["Termo 1: computeSocialCosts()<br/>Predição p(t) + Footprint Exato<br/>+ Dual-Gaussian + Zona Íntima"]
        T2["Termo 2 (opcional): computeSocialMomentumCosts()<br/>Filtro FOV/Raio + Lz0 + Legibilidade SM"]
        DBG["Debug Visual (opcional):<br/>social_people_markers &amp;<br/>~/social_momentum_markers (<=10 Hz)"]
        SUB --> T1 --> T2
        T2 -.-> DBG
      end
    end

    SHIM --> MPPI
    MPPI --> C_STD
    MPPI --> SPC
    C_STD -->|"data.costs"| MPPI
    SPC -->|"data.costs"| MPPI
  end

  TRACK -->|"/people (people_msgs/People)"| PROX
  TRACK -->|"/people (people_msgs/People)"| SUB
  OBS --> C_STD
  PROX --> C_STD
  MPPI -->|"cmd_vel"| VEL["velocity_smoother -> Base Diferencial"]
```

### Estrutura do Pacote

```text
social_mppi_critics/
├── CMakeLists.txt                              # Build C++17 com xtensor/xsimd, -O3, -ffast-math e GTest
├── package.xml                                 # Dependências ROS 2 e exportação pluginlib
├── critics.xml                                 # Registro pluginlib de mppi::critics::SocialPeopleCritic
├── README.md                                   # Documentação técnica de referência
├── config/
│   └── social_people_critic.yaml               # Exemplo standalone de configuração do critic
├── include/social_mppi_critics/
│   └── social_people_critic.hpp                # Estruturas de dados, configuração e interface do critic
├── src/
│   └── social_people_critic.cpp                # Implementação vetorizada (xtensor), TF2 e debug RViz
└── test/
    └── test_social_people_critic.cpp           # 10 testes unitários GTest + benchmarks 1500x56
```

O plugin é carregado automaticamente pelo `mppi::CriticManager` porque a classe reside no namespace `mppi::critics` (o `CriticManager` resolve `"SocialPeopleCritic"` para `"mppi::critics::SocialPeopleCritic"`) e é exportada via `pluginlib_export_plugin_description_file(nav2_mppi_controller critics.xml)`.

---

## 2. Fundamentação Matemática e Algorítmica

### 2.1 Ingestão de `/people`, Transformação TF2 e Sincronização Temporal

#### Thread-Safety e Expiração
O callback `peopleCallback()` executa na thread do executor ROS 2 enquanto `score(CriticData & data)` executa no ciclo determinístico do `controller_server`. Para evitar contenção de lock durante a álgebra vetorial:
- O callback apenas armazena o ponteiro `last_people_msg_` e o instante `last_people_time_` sob `std::mutex`.
- No início de `score()`, `getFreshPeopleInGlobalFrame()` copia o `SharedPtr` sob `std::lock_guard`, verifica se $(t_{\text{now}} - t_{\text{last}}) \le \tau_{\text{timeout}}$ (`people_timeout_s`) e libera o mutex imediatamente antes de qualquer chamada TF2 ou `xtensor`.

#### Transformação Rígida de Posição e Rotação Pura de Velocidade
As trajetórias geradas pelo MPPI (`data.trajectories.x`, `data.trajectories.y`, `data.trajectories.yaws`) estão sempre expressas no `global_frame` do `local_costmap` (`odom`). Quando `msg.header.frame_id != global_frame_`, obtém-se a transformação $T_{\text{global} \leftarrow \text{src}} = (R(\psi_{\text{tf}}), \mathbf{t}_{\text{tf}})$ via `costmap_ros_->getTfBuffer()`:
- A posição sofre transformação afim completa: $\mathbf{p}_i = R(\psi_{\text{tf}})\,\mathbf{p}_i^{\text{src}} + \mathbf{t}_{\text{tf}}$.
- O vetor velocidade sofre **apenas rotação** (sem translação): $\mathbf{v}_i = R(\psi_{\text{tf}})\,\mathbf{v}_i^{\text{src}}$.

Em seguida, pedestres além de `max_person_dist` em relação à pose atual do robô são descartados antes do cálculo vetorial. Cada pedestre $i$ é classificado como estacionário se $\|\mathbf{v}_i\|_2 < v_{\text{stat}}$ (`stationary_vel_threshold`), ou em movimento com orientação cinemática $\theta_i = \text{atan2}(v_{i,y}, v_{i,x})$.

#### Sincronização Temporal com o Rollout do MPPI
Na implementação do `nav2_mppi_controller` (`Optimizer::integrateStateVelocities`), a coluna $k = 0$ de `data.trajectories` representa o estado do robô **após o primeiro passo de integração** $\Delta t = \texttt{model\_dt}$. Ao fatiar o horizonte com passo de subamostragem $s = \texttt{trajectory\_point\_step}$, o $j$-ésimo instante avaliado corresponde a:

$$t_j = (j \cdot s + 1)\,\Delta t, \qquad t_{\text{pred}}(j) = \min\!\big(t_j,\, T_{\max}\big)$$

onde $T_{\max} = \texttt{max\_prediction\_horizon\_s}$ limita a extrapolação linear de velocidade constante para evitar desvios irrealistas em horizontes longos:

$$\mathbf{p}_i(t_j) = \mathbf{p}_{i,0} + \mathbf{v}_i\,t_{\text{pred}}(j)$$

---

### 2.2 Geometria Exata do Robô (`consider_footprint` vs. Circular)

Em plataformas não-circulares e assimétricas como o `slinky_pro` — cujo footprint retangular é $[x_{\min}, x_{\max}] \times [y_{\min}, y_{\max}] = [-0.37, +0.13] \times [-0.21, +0.21]\text{ m}$ no referencial `base_footprint` (com a traseira $24\text{ cm}$ mais longa que a frente em relação ao eixo das rodas) — uma aproximação circular ou subestima colisões traseiras ou superestima a largura frontal em corredores.

O `SocialPeopleCritic` oferece dois modos selecionáveis dinamicamente via `consider_footprint`:

#### Modo A — Footprint Local Exato (`consider_footprint: true`)
Lê o polígono atualizado (já incluindo `footprint_padding`) em `costmap_ros_->getRobotFootprint()`. Para cada trajetória $b \in \{1, \dots, K\}$ e instante $j$, com pose $(x_{b,j}, y_{b,j}, \theta_{b,j})$, transforma o vetor relativo do robô ao pedestre $\mathbf{w} = \mathbf{p}_i(t_j) - [x_{b,j}, y_{b,j}]^T$ para o referencial local do robô usando $\cos\theta_{b,j}$ e $\sin\theta_{b,j}$ (pré-computados **uma única vez** fora do loop de pedestres):

$$\begin{bmatrix} r_x \\ r_y \end{bmatrix} = \begin{bmatrix} \cos\theta_{b,j} & \sin\theta_{b,j} \\ -\sin\theta_{b,j} & \cos\theta_{b,j} \end{bmatrix} \begin{bmatrix} p_{i,x}(t_j) - x_{b,j} \\ p_{i,y}(t_j) - y_{b,j} \end{bmatrix}$$

- **Caminho Rápido Analítico $O(1)$ (Footprint Retangular Alinhado aos Eixos)**: detectado automaticamente em `buildFootprintGeometry()` quando o polígono possui 4 vértices sobre sua caixa envolvente (caso do `slinky_pro` e `lenny_pro`). O ponto mais próximo da superfície do robô ao pedestre é obtido em uma única operação vetorizada:

$$c_x = \text{clip}(r_x, x_{\min}, x_{\max}), \qquad c_y = \text{clip}(r_y, y_{\min}, y_{\max}), \qquad \mathbf{l} = \begin{bmatrix} r_x - c_x \\ r_y - c_y \end{bmatrix}$$

- **Caminho Geral Vetorizado (Polígonos Arbitrários de $M$ Vértices)**: projeta $(r_x, r_y)$ em cada uma das $M$ arestas para encontrar o vetor mínimo $\mathbf{l}$ e executa teste de inclusão *ray-casting* vetorizado em ponto flutuante SIMD (`xt::fmod(crossings, 2.0f) > 0.5f`), zerando $\mathbf{l} = \mathbf{0}$ caso o centroide do pedestre esteja dentro do polígono.

Em ambos os casos, a distância exata superfície-do-robô até o centro do pedestre é $d_{\text{surf}} = \|\mathbf{l}\|_2$, e o vetor do pedestre até o ponto mais próximo da superfície do robô no referencial global é recuperado rotacionando $-\mathbf{l}$ de volta por $+\theta_{b,j}$:

$$\mathbf{q}_{\text{rel}} = R(\theta_{b,j})(-\mathbf{l}) = \begin{bmatrix} -l_x \cos\theta_{b,j} + l_y \sin\theta_{b,j} \\ -l_x \sin\theta_{b,j} - l_y \cos\theta_{b,j} \end{bmatrix}$$

#### Modo B — Aproximação Circular (`consider_footprint: false`)
Usa `robot_radius` (ou o raio inscrito `costmap_ros_->getLayeredCostmap()->getInscribedRadius()` se `robot_radius <= 0`):

$$d_{\text{center}} = \|\mathbf{q}_{b,j} - \mathbf{p}_i(t_j)\|_2, \qquad d_{\text{surf}} = \max(0,\, d_{\text{center}} - R_{\text{robô}}), \qquad \mathbf{q}_{\text{rel}} = \frac{d_{\text{surf}}}{d_{\text{center}}}(\mathbf{q}_{b,j} - \mathbf{p}_i(t_j))$$

---

### 2.3 Termo 1 — Zona Pessoal Assimétrica (*Dual-Gaussian*) e Zona Íntima Severa

Para cada pedestre $i$, a superfície mais próxima do robô $\mathbf{q}_{\text{rel}}$ é avaliada em dois componentes somados:

#### A. Zona Pessoal Assimétrica (*Dual-Gaussian*)
Quando o pedestre está em movimento ($\|\mathbf{v}_i\|_2 \ge v_{\text{stat}}$), projeta-se $\mathbf{q}_{\text{rel}}$ no referencial alinhado à direção de caminhada $\theta_i$:

$$u_{\text{long}} = q_{\text{rel},x}\cos\theta_i + q_{\text{rel},y}\sin\theta_i, \qquad u_{\text{lat}} = -q_{\text{rel},x}\sin\theta_i + q_{\text{rel},y}\cos\theta_i$$

O desvio-padrão lateral/traseiro é $\sigma_s = \texttt{personal\_sigma\_side}$, enquanto o desvio-padrão frontal dilata-se em função da razão de alongamento $\rho_F$ (`front_elongation_ratio`) e da velocidade do pedestre:

$$\sigma_f = \sigma_s \cdot \max(1.0,\, \rho_F) \cdot \big(1 + k_v \|\mathbf{v}_i\|_2\big)$$

O campo pessoal contínuo $C^1$ é então:

$$E_{b,j}^{(i)} = -\frac{1}{2}\left(\frac{u_{\text{long}}^2}{\sigma_{\text{long}}^2} + \frac{u_{\text{lat}}^2}{\sigma_s^2}\right), \qquad \sigma_{\text{long}} = \begin{cases} \sigma_f, & u_{\text{long}} \ge 0 \\ \sigma_s, & u_{\text{long}} < 0 \end{cases}$$

$$C_{\text{pers}}^{(i)}(b, j) = \begin{cases} \exp\!\big(E_{b,j}^{(i)}\big), & E_{b,j}^{(i)} > -4.0 \\ 0, & \text{caso contrário} \end{cases}$$

Quando o pedestre está estacionário, o campo simplifica-se para a forma isotrópica $E_{b,j}^{(i)} = -d_{\text{surf}}^2 / (2\sigma_s^2)$. O truncamento em $E > -4.0$ ($\exp(-4) \approx 0.0183$) elimina ruído numérico de cauda longa sem introduzir degraus perceptíveis.

#### B. Penalidade Severa na Zona Íntima
Para impedir que o otimizador MPPI sacrifique o espaço íntimo humano diante de pesos altos de atração ao objetivo (`GoalCritic`, `PathFollowCritic`), aplica-se uma penalidade alta e estritamente decrescente com $d_{\text{surf}}$ dentro de $R_{\text{int}}$ (`intimate_radius`):

$$C_{\text{int}}^{(i)}(b, j) = \begin{cases} C_{\text{int,base}} \left(1 + \dfrac{R_{\text{int}} - d_{\text{surf}}}{\max(0.05,\, R_{\text{int}})}\right), & d_{\text{surf}} < R_{\text{int}} \\ 0, & \text{caso contrário} \end{cases}$$

Note que o termo de penetração $(R_{\text{int}} - d_{\text{surf}}) / R_{\text{int}}$ garante um gradiente bem definido caso o robô já inicie próximo ao pedestre, direcionando as trajetórias para fora da zona íntima em vez de gerar um platô constante.

#### C. Agregação do Termo 1
Somando sobre todos os pedestres próximos e normalizando pelo número de passos avaliados $N_t$:

$$J_{\text{prox}}(b) = \left[\left(\frac{1}{N_t}\sum_{i=1}^{N}\sum_{j=0}^{N_t - 1}\Big(C_{\text{pers}}^{(i)}(b, j) + C_{\text{int}}^{(i)}(b, j)\Big)\right) \cdot w_{\text{social}}\right]^{p}$$

onde $w_{\text{social}} = \texttt{cost\_weight}$ e $p = \texttt{cost\_power}$.

---

### 2.4 Termo 2 — *Social Momentum* (Legibilidade e Consistência do Lado de Passagem)

Campos potenciais puramente repulsivos (como Gaussianas proxêmicas) sofrem de simetria em encontros frontais ou oblíquos: pequenas perturbações podem fazer o controlador alternar entre desviar pela esquerda e pela direita (*freezing robot* ou hesitação ilegível). O termo de **Social Momentum** (inspirado em Mavrogiannis et al., 2018; 2022) quebra essa ambiguidade premiando trajetórias que **mantêm e amplificam de forma legível o sentido de rotação orbital (lado de passagem) já estabelecido** entre o robô e cada pedestre reativo.

Este bloco é controlado pela flag dinâmica `enable_social_momentum` — quando `false`, é completamente ignorado com custo zero de CPU.

#### A. Filtragem de Agentes Reativos
A partir do estado instantâneo do robô $(\mathbf{q}_r, \theta_r, \mathbf{v}_r)$ em `odom` (obtido de `data.state.pose` e `data.state.speed` rotacionado por $\theta_r$), um pedestre $i$ é classificado como **agente reativo** se e somente se:
1. $10^{-3}\text{ m} < d_{i,0} = \|\mathbf{q}_r - \mathbf{p}_i\|_2 \le R_{\text{SM}}$ (`sm_interaction_radius`);
2. $|\Delta\theta_i| = \left|\text{wrap}_{[-\pi,\pi]}\big(\text{atan2}(p_{i,y} - q_{r,y},\; p_{i,x} - q_{r,x}) - \theta_r\big)\right| \le \theta_{\text{FOV}}$ (`sm_fov_angle`, padrão $\pi/2$, i.e., hemisfério frontal $[-90^\circ, +90^\circ]$).

#### B. Momento Angular Par-a-Par Atual ($L_{z,0}$) e Lado Desejado
Define-se o componente $z$ do momento angular relativo em torno do ponto médio par-a-par $\mathbf{p}_C = \frac{1}{2}(\mathbf{q}_r + \mathbf{p}_i)$:

$$L_{z,0}^{(i)} = \frac{1}{2}\Big((q_{r,x} - p_{i,x})(v_{r,y} - v_{i,y}) - (q_{r,y} - p_{i,y})(v_{r,x} - v_{i,x})\Big)$$

- $L_{z,0}^{(i)} > 0$: rotação **anti-horária (CCW)** $\iff$ passagem natural pela **direita** (ex.: pedestre à esquerda do robô vindo em sentido contrário).
- $L_{z,0}^{(i)} < 0$: rotação **horária (CW)** $\iff$ passagem natural pela **esquerda** (ex.: pedestre à direita do robô vindo em sentido contrário).

Quando a aproximação é frontal ou ambígua ($|L_{z,0}^{(i)}| < \varepsilon_{\text{deadband}}$), aplica-se a norma cultural de desempate configurada em `sm_dominant_side`:

$$s_i^* = \begin{cases} s_{\text{default}}, & |L_{z,0}^{(i)}| < \varepsilon_{\text{deadband}} \\ \text{sign}\!\big(L_{z,0}^{(i)}\big), & \text{caso contrário} \end{cases}, \qquad s_{\text{default}} = \begin{cases} +1, & \texttt{"right"} \\ -1, & \texttt{"left"} \end{cases}$$

Cada interação recebe peso inversamente proporcional à distância inicial: $w_i = 1 / \max(d_{i,0},\; 0.5)$.

#### C. Avaliação Vetorizada Não-Negativa na Janela de Legibilidade
O termo de legibilidade atua sobre a janela inicial curta $T_{\text{SM}} = \texttt{sm\_horizon\_s}$ (padrão $1.2\text{ s}$), fatiada até $k_{\max} = \min\!\big(T_{\text{steps}},\, \lceil T_{\text{SM}} / \Delta t \rceil\big)$ com passo `trajectory_point_step`.

As velocidades das trajetórias amostradas no frame global $(\hat{v}_{r,x}, \hat{v}_{r,y})$ são obtidas diretamente de `data.state.vx` (e `data.state.vy` para modelos holonômicos) rotacionadas por `traj_yaws`, com *fallback* automático por diferenças finitas caso o shape de `state.vx` difira de `trajectories.x`.

Para cada pedestre reativo $i$, calcula-se o momento angular alinhado ao sinal desejado em cada passo $(b, j)$:

$$L_{\text{aligned}}^{(i)}(b, j) = \frac{s_i^*}{2}\Big(\big(x_{b,j} - p_{i,x}(t_j)\big)\big(\hat{v}_{r,y}(b,j) - v_{i,y}\big) - \big(y_{b,j} - p_{i,y}(t_j)\big)\big(\hat{v}_{r,x}(b,j) - v_{i,x}\big)\Big)$$

O custo por passo é formulado de maneira **estritamente não-negativa** (deslocado por $+g_{\text{leg}}$, o que é matematicamente invariante no *softmax* do MPPI e evita custos negativos em logs e testes):

$$C_{\text{SM}}^{(i)}(b, j) = \begin{cases} g_{\text{leg}}\left(1 - \tanh\!\left(\dfrac{L_{\text{aligned}}^{(i)}(b, j)}{L_{\text{scale}}}\right)\right) \in [0,\; g_{\text{leg}}), & L_{\text{aligned}}^{(i)}(b, j) > 0 \\ g_{\text{leg}} + p_{\text{inv}}, & L_{\text{aligned}}^{(i)}(b, j) \le 0 \end{cases}$$

Por fim, o custo agregado do *Social Momentum* somado em `data.costs` é a média ponderada sobre os agentes reativos:

$$J_{\text{SM}}(b) = w_{\text{SM}} \cdot \frac{\sum_{i \in \mathcal{R}} w_i \left(\frac{1}{N_{\text{SM}}}\sum_{j=0}^{N_{\text{SM}}-1} C_{\text{SM}}^{(i)}(b, j)\right)}{\sum_{i \in \mathcal{R}} w_i}$$

onde $w_{\text{SM}} = \texttt{sm\_cost\_weight}$, $g_{\text{leg}} = \texttt{sm\_legibility\_gain}$, $L_{\text{scale}} = \texttt{sm\_momentum\_scale}$ e $p_{\text{inv}} = \texttt{sm\_inversion\_penalty}$.

---

### 2.5 Otimizações de Desempenho em Tempo Real (`xtensor` / SIMD)

Para sustentar o ciclo de $20\text{–}30\text{ Hz}$ com $1500$ trajetórias $\times 56$ passos em CPU embarcada:
- **Compilação SIMD**: habilita `-DXTENSOR_ENABLE_XSIMD`, `-DXTENSOR_USE_XSIMD`, `xtensor::optimize`, `xtensor::use_xsimd` e `-O3 -finline-limit=10000000 -ffp-contract=fast -ffast-math` (mesmo perfil do `nav2_mppi_controller`).
- **Zero Alocações por Pedestre**: todos os buffers 2D intermediários (`rx`, `ry`, `lx`, `ly`, `d_surf_sq`, `rel_x_world`, `rel_y_world`, `long_coord`, `lat_coord`, `step_cost`, `aligned_L`, `sm_step_cost`) são pré-alocados uma única vez fora dos loops de pedestres e preenchidos *in-place* via `xt::noalias(...)`.
- **Trigonometria Compartilhada**: `cos(traj_yaws)` e `sin(traj_yaws)` são avaliados uma única vez por ciclo, independentemente do número de pedestres $N$.
- **Avaliação Estrita de `sqrt` e `exp`**: fora da zona íntima, a Gaussiana usa diretamente `d_surf_sq` / quadrados locais, e o `sqrt` da penalidade íntima só impacta células onde `d_surf_sq < intimate_r_sq`.
- **Reduções Imediatas**: `xt::sum(..., {1}, immediate)` e `xt::mean(..., {1}, immediate)` evitam árvores de expressão *lazy* desnecessárias.
- **Guarda de Custo Zero em Debug**: quando `sm_debug_markers == false` ou `sm_debug_pub_->get_subscription_count() == 0`, nenhuma mensagem `MarkerArray` é construída.

---

## 3. Integração na Stack Nav2 e Tópicos ROS 2

### 3.1 Papel Complementar com `nav2_proxemic_layer` e Demais Critics do MPPI

| Camada / Critic | Domínio | O que modela | Papel na Decisão |
| :--- | :--- | :--- | :--- |
| **`nav2_proxemic_layer`** (`local_costmap`) | Espacial ($t = 0$) | Proxêmica individual em $t=0$, *Information Process Space* e **grupos conversacionais (*O-Space* / *p-Space*)** | Impede o planejador e o `CostCritic` de atravessar conversas ou encostar em pessoas paradas |
| **`CostCritic`** (`MPPI`) | Espacial ($t = 0$) | Mapa de custos estático + obstáculos 2D/3D (LiDAR + RealSense STVL) + camada proxêmica | Garante segurança física contra paredes, mobília e *O-Space* |
| **`SocialPeopleCritic` — Termo 1** (`MPPI`) | **Espaço-Temporal ($t \in (0, T]$)** | Predição futura $\mathbf{p}_i(t)$ + **footprint exato** + *Dual-Gaussian* frontal + barreira íntima | Desvio antecipatório de pedestres em movimento sem invadir a zona íntima |
| **`SocialPeopleCritic` — Termo 2** (`MPPI`) | **Espaço-Temporal ($t \in (0, T_{\text{SM}}]$)** | Momento angular par-a-par (*Social Momentum*) | Garante **legibilidade** e consistência do lado de passagem, eliminando hesitação |
| **`RotationShimController`** | Pré/Pós-controle | Rotação no lugar para alinhamento inicial ($> 45^\circ$) e orientação final do *goal* | Evita que o MPPI inicie trajetórias de costas em metas atrás do robô |

### 3.2 Configuração de Referência (`navigation.yaml`)

Configuração ativa em [`src/socialdroids/robot_nav/config/navigation.yaml`](../../socialdroids/robot_nav/config/navigation.yaml):

```yaml
controller_server:
  ros__parameters:
    FollowPath:
      plugin: "nav2_rotation_shim_controller::RotationShimController"
      closed_loop: false
      forward_sampling_distance: 0.3
      angular_dist_threshold: 0.78
      angular_disengage_threshold: 0.25
      rotate_to_heading_angular_vel: 0.5
      max_angular_accel: 1.5
      simulate_ahead_time: 0.5
      rotate_to_goal_heading: true

      primary_controller: "nav2_mppi_controller::MPPIController"
      time_steps: 56
      model_dt: 0.05
      batch_size: 1500
      vx_std: 0.5
      vy_std: 0.0
      wz_std: 1.0
      vx_max: 0.4
      vx_min: -0.2
      vy_max: 0.0
      wz_max: 0.7
      motion_model: "DiffDrive"

      critics: [
        "ConstraintCritic",
        "CostCritic",
        "SocialPeopleCritic",
        "GoalCritic",
        "GoalAngleCritic",
        "PathAlignCritic",
        "PathFollowCritic",
        "PathAngleCritic",
        "PreferForwardCritic"
      ]

      SocialPeopleCritic:
        enabled: true
        cost_power: 1
        cost_weight: 15.0
        people_topic: "/people"
        people_timeout_s: 1.5
        max_person_dist: 6.0
        max_prediction_horizon_s: 2.5
        trajectory_point_step: 2
        consider_footprint: true
        robot_radius: 0.25
        intimate_radius: 0.45
        intimate_cost: 200.0
        personal_sigma_side: 0.45
        front_elongation_ratio: 2.0
        velocity_elongation_gain: 0.50
        stationary_vel_threshold: 0.12
        debug_mode: true
        # Social Momentum (legible passing side)
        enable_social_momentum: true
        sm_cost_weight: 6.0
        sm_interaction_radius: 3.5
        sm_fov_angle: 1.5708
        sm_horizon_s: 1.2
        sm_deadband: 0.05
        sm_dominant_side: "right"
        sm_legibility_gain: 1.0
        sm_momentum_scale: 0.5
        sm_inversion_penalty: 2.5
        sm_debug_markers: true
        sm_debug_topic: "~/social_momentum_markers"
```

### 3.3 Tópicos ROS 2 e Visualização de Debug no RViz

| Direção | Tópico | Tipo | QoS | Descrição |
| :--- | :--- | :--- | :--- | :--- |
| **Subscrito** | `/people` (`people_topic`) | `people_msgs/msg/People` | `SensorDataQoS` (*Best Effort*) | Detecções e velocidades de pedestres rastreados pelo `social_perception`. |
| **Publicado** | `/social_people_markers` *(quando `debug_mode: true`)* | `visualization_msgs/msg/MarkerArray` | `SystemDefaultsQoS` | Cilindro vermelho da zona íntima atual (`intimate_zones`), linha laranja da trajetória predita $\mathbf{p}_i(t)$ (`predicted_paths`) e cilindro laranja translúcido no fim do horizonte (`predicted_intimate_end`). |
| **Publicado** | `/controller_server/social_momentum_markers` (`sm_debug_topic`) | `visualization_msgs/msg/MarkerArray` | `SystemDefaultsQoS` | Arcos curvados de *Social Momentum* limitados a $\le 10\text{ Hz}$ (só constrói/publica quando `sm_debug_markers: true` e há subscribers). |

#### Legenda Visual do Debug de *Social Momentum*
Para cada agente reativo $i$, no ponto médio $\mathbf{p}_C = \frac{1}{2}(\mathbf{q}_r + \mathbf{p}_i)$ em $z = 0.25\text{ m}$ (acima do costmap), são publicados três marcadores (`sm_arc`, `sm_arrowhead` e `sm_label`), precedidos por `DELETEALL`:
- **Arco Anti-Horário Verde-Água** `(r=0.10, g=0.85, b=0.35)` — `desired_sign > 0`: passagem pela **direita** (rótulo `"R"` ou `"R (default)"`).
- **Arco Horário Laranja** `(r=1.00, g=0.55, b=0.10)` — `desired_sign < 0`: passagem pela **esquerda** (rótulo `"L"` ou `"L (default)"`).
- **Transparência (`alpha`)**: `0.90` quando o lado vem do momento angular observado ($|L_{z,0}| \ge \texttt{sm\_deadband}$); `0.55` (com sufixo `"(default)"` no texto em $z = 0.45\text{ m}$) quando o lado foi decidido pela regra de desempate `sm_dominant_side`.
- **Limpeza Automática**: ao desabilitar `enable_social_momentum` ou `sm_debug_markers`, ou quando nenhum pedestre está na zona reativa, publica um único `DELETEALL` para limpar imediatamente o RViz.

---

## 4. Referência Completa de Parâmetros

Todos os parâmetros são declarados com `rcl_interfaces::msg::ParameterDescriptor` (incluindo descrição textual, faixas numéricas e flag `read_only`), permitindo inspeção completa via:

```bash
ros2 param describe /controller_server FollowPath.SocialPeopleCritic.enable_social_momentum
```

### Parâmetros Gerais, Proxêmica, Zona Íntima e Geometria

| Parâmetro | Tipo | Default | Faixa | Dinâmico | Descrição |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `enabled` | `bool` | `true` | — | Sim | Habilita/desabilita o `SocialPeopleCritic` inteiro. |
| `people_topic` | `string` | `"/people"` | *read-only* | Não | Tópico `people_msgs/msg/People` de entrada. |
| `debug_mode` | `bool` | `false` | *read-only* | Não | Cria publisher `social_people_markers` para predições e zonas íntimas. |
| `cost_weight` | `double` | `15.0` | `[0.0, 500.0]` | Sim | Peso global $w_{\text{social}}$ do termo proxêmico + zona íntima. |
| `cost_power` | `int` | `1` | `[1, 4]` | Sim | Expoente $p$ aplicado ao custo social normalizado. |
| `people_timeout_s` | `double` | `1.5` | `[0.1, 10.0]` s | Sim | Idade máxima das mensagens de `/people` antes de descartá-las. |
| `max_person_dist` | `double` | `6.0` | `[0.5, 30.0]` m | Sim | Distância máxima do robô para incluir pedestres no cálculo. |
| `max_prediction_horizon_s` | `double` | `2.5` | `[0.1, 10.0]` s | Sim | Limite $T_{\max}$ de extrapolação linear $\mathbf{p}_i(t)$. |
| `trajectory_point_step` | `int` | `2` | `[1, 10]` | Sim | Passo $s$ de subamostragem temporal sobre o horizonte do MPPI. |
| `consider_footprint` | `bool` | `true` | — | Sim | Usa footprint poligonal exato (`true`) ou raio circular (`false`). |
| `robot_radius` | `double` | `0.25` | `[0.0, 2.0]` m | Sim | Raio circular do robô quando `consider_footprint: false` ($\le 0$ usa raio inscrito). |
| `intimate_radius` | `double` | `0.45` | `[0.0, 2.0]` m | Sim | Raio íntimo $R_{\text{int}}$ medido da superfície do robô ao centro do pedestre. |
| `intimate_cost` | `double` | `200.0` | `[0.0, 10000.0]` | Sim | Penalidade base $C_{\text{int,base}}$ aplicada dentro de `intimate_radius`. |
| `personal_sigma_side` | `double` | `0.45` | `[0.05, 3.0]` m | Sim | Desvio-padrão lateral/traseiro $\sigma_s$ da *Dual-Gaussian*. |
| `front_elongation_ratio` | `double` | `2.0` | `[1.0, 6.0]` | Sim | Razão de alongamento frontal $\rho_F$ quando o pedestre caminha. |
| `velocity_elongation_gain` | `double` | `0.50` | `[0.0, 3.0]` s/m | Sim | Ganho cinemático $k_v$ de dilatação frontal por velocidade $\|\mathbf{v}_i\|_2$. |
| `stationary_vel_threshold` | `double` | `0.12` | `[0.01, 1.0]` m/s | Sim | Limiar $v_{\text{stat}}$ abaixo do qual o pedestre é tratado como parado. |

### Parâmetros de *Social Momentum*

| Parâmetro | Tipo | Default | Faixa | Dinâmico | Descrição |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `enable_social_momentum` | `bool` | `true` | — | Sim | Liga/desliga o cálculo do termo *Social Momentum* (testes A/B). |
| `sm_cost_weight` | `double` | `6.0` | `[0.0, 200.0]` | Sim | Peso global $w_{\text{SM}}$ somado em `data.costs`. |
| `sm_interaction_radius` | `double` | `3.5` | `[0.5, 15.0]` m | Sim | Distância máxima $R_{\text{SM}}$ para considerar um pedestre reativo. |
| `sm_fov_angle` | `double` | `1.5708` | `[0.1, 3.1416]` rad | Sim | Semi-ângulo do FOV frontal ($\pi/2 \approx 90^\circ$ de cada lado). |
| `sm_horizon_s` | `double` | `1.2` | `[0.1, 5.0]` s | Sim | Janela temporal inicial $T_{\text{SM}}$ avaliada para legibilidade. |
| `sm_deadband` | `double` | `0.05` | `[0.0, 1.0]` | Sim | Limiar $\varepsilon_{\text{deadband}}$ em $|L_{z,0}|$ para acionar o desempate. |
| `sm_dominant_side` | `string` | `"right"` | `"right" \| "left"` | Sim | Lado de desempate em encontros ambíguos (`"right"` = $+1$ CCW; `"left"` = $-1$ CW). |
| `sm_legibility_gain` | `double` | `1.0` | `[0.0, 20.0]` | Sim | Ganho $g_{\text{leg}}$ da recompensa saturada de legibilidade. |
| `sm_momentum_scale` | `double` | `0.5` | `[0.05, 5.0]` | Sim | Escala $L_{\text{scale}}$ dentro de $\tanh(L_{\text{aligned}} / L_{\text{scale}})$. |
| `sm_inversion_penalty` | `double` | `2.5` | `[0.0, 50.0]` | Sim | Penalidade adicional $p_{\text{inv}}$ quando $L_{\text{aligned}} \le 0$ (inversão de lado). |
| `sm_debug_markers` | `bool` | `false` | — | Sim | Habilita/desabilita dinamicamente os arcos curvados no RViz. |
| `sm_debug_topic` | `string` | `"~/social_momentum_markers"` | *read-only* | Não | Tópico de saída do `MarkerArray` de *Social Momentum*. |

---

## 5. Compilação, Testes Unitários e Benchmarks

### Compilação em Modo `Release` (Recomendado para Ativar SIMD e `-O3`)

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
colcon build --symlink-install --packages-select social_mppi_critics --cmake-args -DCMAKE_BUILD_TYPE=Release
```

### Execução dos Testes Automatizados (`ament_cmake_gtest`)

```bash
source install/setup.bash
colcon test --packages-select social_mppi_critics --event-handlers console_direct+
colcon test-result --test-result-base build/social_mppi_critics --verbose
```

### Cobertura da Suíte de Testes (`test/test_social_people_critic.cpp`)

| Teste | O que valida |
| :--- | :--- |
| `ExtractPeopleInFrameTransformsPosAndRotatesVel` | Transformação TF2 `map -> odom` (translação+rotação em posição; rotação pura no vetor velocidade). |
| `SpatioTemporalPredictionPenalizesFutureInterceptOverPastPosition` | Custo de interceptar $\mathbf{p}_i(t)$ no futuro é $> 10\times$ maior do que passar pela posição antiga ($t=0$). |
| `AsymmetricDualGaussianPenalizesFrontMoreThanRear` | Mesma distância à frente de um pedestre em movimento gera custo $> 2\times$ maior do que atrás. |
| `AsymmetricFootprintDistinguishesExtendedRearFromFront` | Com o footprint real do `slinky_pro`, distingue a traseira estendida ($-0.37\text{ m}$) da frente ($+0.13\text{ m}$) à mesma distância de centroide; em modo circular, ambos recebem custo idêntico. |
| `GeneralPolygonFallbackMatchesRectangularDistance` | Consistência numérica entre o caminho rápido retangular $O(1)$ e o fallback geral de polígono + *ray-casting*. |
| `PluginlibLoadsSocialPeopleCritic` | Descoberta e instanciação real via `pluginlib::ClassLoader<mppi::critics::CriticFunction>`. |
| `SocialMomentumReactiveFilterAndSign` | Sinais CCW ($+1$) / CW ($-1$), desempate por `sm_dominant_side` (`"right"`/`"left"`) dentro de `sm_deadband`, e rejeição por FOV e `sm_interaction_radius`. |
| `SocialMomentumCostPenalizesInversionAndIsNonNegative` | Não-negatividade estrita, penalização severa de trajetórias que invertem o lado, equivalência do fallback por diferenças finitas e custo nulo quando `enable_social_momentum: false`. |
| `PerformanceBenchmark1500x56With5Pedestrians` | Benchmark do Termo 1 em `1500 x 56`, `step=2`, `5` pedestres, `consider_footprint=true`: **`~6.50 ms/ciclo`** ($\approx 1.30\text{ ms/pedestre}$). |
| `PerformanceBenchmarkWithSocialMomentum1500x56` | Benchmark combinado (Termo 1 + Termo 2 SM) em `1500 x 56`, `step=2`, `5` pedestres reativos: **`~10.83 ms/ciclo`** ($\approx 0.86\text{ ms/pedestre}$ extras para o SM). |

---

## 6. Guia Prático de Tuning e Protocolo de Experimentos A/B

### Dicas de Sintonia por Cenário e Sintoma

| Sintoma Observado | Causa Provável | Ajuste Recomendado |
| :--- | :--- | :--- |
| **Robô corta a frente de pedestres caminhando** | `cost_weight` ou `front_elongation_ratio` baixos frente a `GoalCritic` / `PathFollowCritic`, ou `max_prediction_horizon_s` curto demais. | Aumentar `cost_weight` (`15 -> 25`), `front_elongation_ratio` (`2.0 -> 2.5`) ou `velocity_elongation_gain` (`0.5 -> 0.8`). |
| **Robô hesita ou alterna entre desviar pela esquerda e pela direita** | Falta de quebra de simetria ou `sm_cost_weight` / `sm_inversion_penalty` fracos. | Garantir `enable_social_momentum: true`, aumentar `sm_cost_weight` (`6.0 -> 10.0`) e/ou `sm_inversion_penalty` (`2.5 -> 4.0`). |
| **Desvios excessivamente largos em corredores estreitos** | `personal_sigma_side` alto ou penalização dupla forte somando `nav2_proxemic_layer` + `SocialPeopleCritic`. | Reduzir `personal_sigma_side` (`0.45 -> 0.35`), manter `intimate_radius: 0.45` e, se necessário, reduzir `context_scale_factor` na `ProxemicLayer` (ex.: `0.7`). |
| **Robô trava (*freezing*) cercado por vários pedestres** | `intimate_cost * cost_weight` satura todas as trajetórias ou `max_prediction_horizon_s` longo projeta pedestres em cima de toda a passagem. | Reduzir `max_prediction_horizon_s` (`2.5 -> 1.8`), verificar se `vx_std` / `wz_std` do MPPI são amplos o suficiente (`0.5` / `1.0`) para amostrar manobras de desvio ou parada suave. |
| **Atraso no ciclo do `controller_server` (missed control cycle)** | Muitos pedestres simultâneos em `batch_size=1500` ou debug visual ativo em rede lenta. | Aumentar `trajectory_point_step` (`2 -> 3` ou `4`), reduzir `max_person_dist` (`6.0 -> 4.5`) e definir `debug_mode: false` / `sm_debug_markers: false` em produção. |

### Protocolo Rápido para Experimentos A/B em Tempo Real (Sem Reiniciar o Nav2)

Como `enable_social_momentum`, `sm_cost_weight`, `sm_dominant_side` e `sm_debug_markers` são parâmetros dinâmicos, experimentos comparativos (ex.: para validação na tese de doutorado) podem ser alternados instantaneamente:

```bash
# Condição A (Baseline: Proxêmica Espaço-Temporal + Zona Íntima, SEM Social Momentum)
ros2 param set /controller_server FollowPath.SocialPeopleCritic.enable_social_momentum false

# Condição B (Completa: Proxêmica Espaço-Temporal + Social Momentum + Arcos RViz)
ros2 param set /controller_server FollowPath.SocialPeopleCritic.enable_social_momentum true
ros2 param set /controller_server FollowPath.SocialPeopleCritic.sm_debug_markers true
ros2 param set /controller_server FollowPath.SocialPeopleCritic.sm_cost_weight 6.0
```

---

## 7. Referências Bibliográficas

1. **Hall, E. T.** (1966). *The Hidden Dimension*. Doubleday.
2. **Kirby, R.** (2010). *Social Robot Navigation*. PhD Thesis, Robotics Institute, Carnegie Mellon University.
3. **Williams, G., Wagener, N., Goldfain, B., Drews, P., Rehg, J. M., Boots, B., & Theodorou, E. A.** (2017). Information Theoretic MPC for Model-Based Reinforcement Learning. *IEEE International Conference on Robotics and Automation (ICRA)*.
4. **Mavrogiannis, C. I., Thomason, W. B., & Knepper, R. A.** (2018). Social Momentum: A Framework for Legible Navigation in Dynamic Multi-Agent Environments. *ACM/IEEE International Conference on Human-Robot Interaction (HRI)*.
5. **Mavrogiannis, C., Balasubramanian, K., Poddar, S., Gandra, A., & Srinivasa, S. S.** (2022). Winding Through: Crowd Navigation via Topological Invariance. *IEEE Robotics and Automation Letters (RA-L)*.
6. **Macenski, S., Booker, M., & Wallace, J.** (2023). Open-Source, Cost-Aware Kinematically Feasible Planning for Mobile and Surface Robotics. *Nav2 MPPI Controller*.
