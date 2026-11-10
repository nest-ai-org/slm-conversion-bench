# SPEC v2 — slm-conversion-bench

**Execução empírica de "Small Language Models are the Future of Agentic AI"**
(Belcak et al., NVIDIA Research, arXiv 2506.02153, v3 de 22/09/2026)

Versão 2.4, de 10/11/2026. A v2 é de 30/09/2026 e substitui a v1, que continua preservada em `SPEC-v1.md`. A v2.1 aplica as correções de uma auditoria de validade feita antes de qualquer execução paga (seção 11.1). A v2.2 troca o professor open-weight por um LLM fechado de nível de produção, por custo, antes do Estágio 0 (seção 11.2). A v2.3 manda as chamadas do K1 pela assinatura do autor, com autorização verbal do fornecedor só para este projeto, também antes do Estágio 0 (seção 11.3). A v2.4, depois do Estágio 0 (23/10/2026) e antes do pré-registro, alinha a spec ao que rodou e às mudanças registradas em `prereg/DEVIATIONS.md`: o K1 pela API paga, a unidade da regra do k do B1, o veredito do Apêndice B sem chamadas de reparo suficientes e a amostra do S2 nos call sites do agente (seção 11.4). A seção 11 diz o que mudou e por quê.

## Como ler este documento

**O paper.** É um *position paper*. Afirma que SLMs são o futuro da IA agêntica, sustenta a posição com argumentos e propõe um algoritmo de conversão LLM→SLM (S1–S6), mas não contém nenhum experimento. Os "estudos de caso" do Apêndice B são estimativas.

**O que esta POC faz.** Executa o algoritmo do paper de ponta a ponta num agente open-source real, com o protocolo fixado antes de qualquer resultado. A pergunta central é a da v1: **descobrir se melhora, quanto melhora e qual passo do algoritmo entrega o ganho**. Em termos operacionais:
- quais chamadas do agente um SLM especializado assume **sem perder qualidade** frente ao LLM que o agente usa;
- se isso vale também frente à **alternativa mais barata que não exige treino**;
- a que **custo por tarefa correta**.

**Alcance da pergunta "qual passo entrega o ganho".** No núcleo, a contribuição é **medida** para o S5 (especialização: B3 × B4) e para o S6 (alocação: B4 × B5). S1–S4 são **executados e descritos**, mas a contribuição deles não é medida no núcleo (tabela da seção 5).

**Rótulos.** V (visões), A (argumentos), AV (visões alternativas), CA (contra-argumentos), B (barreiras), S (passos do algoritmo) e WD (definições) são os do paper. D são decisões nossas (seção 10). Toda citação ao paper traz a página do PDF da v3.

**Regra de nível.** Esta spec não nomeia modelos, provedores nem bibliotecas. Isso vai para a configuração e para as sessões de desenvolvimento. Aqui, "LLM de produção", "professor", "alternativa barata" e "SLMs" são papéis.
- **Exceção declarada:** o agente (CHESS) e o benchmark (BIRD e Arcwise-Plat-SQL) são nomeados, porque são o **objeto** do teste, não uma escolha de implementação.

**Formato de cada item.** O documento responde três perguntas: **o que o paper diz**, **o que executamos** e **o que isso reproduz**. Quando um item não é testável nesta POC, isso é dito.

---

## 1. Posição (Seção 2 do paper)

### Definições

**Paper (p.2).**
- **WD1:** SLM é um modelo que cabe num dispositivo eletrônico de consumo e faz inferência com latência prática para servir as requisições agênticas de um usuário.
- **WD2:** LLM é um modelo que não é SLM.
- Em 2025, os autores dizem que ficariam confortáveis em considerar SLM a maioria dos modelos abaixo de 10 bilhões de parâmetros.

**Executamos.** Adotamos WD1 e WD2.
- Os SLMs candidatos saem da triagem do S4 (seção 4), dentro de ~10B.
- Uma rodada no dispositivo de consumo do autor é opcional, e entra como dado para honrar a WD1 literalmente.

### As três visões

**Paper (p.2–3).**
- Os SLMs são (V1) suficientemente poderosos, (V2) inerentemente mais adequados e (V3) necessariamente mais econômicos para a vasta maioria das invocações de LM em sistemas agênticos.
- Os autores dizem que não fazem recomendação nem impõem obrigação: *"We do not make a recommendation or try to impose an obligation"* (p.2).
- Atribuem a leitura como "Humean moral ought" a outros: *"represents to many… a Humean moral ought"* (p.3).

**Esta POC** não testa o valor. Testa as premissas empíricas:

| Visão | O que o paper afirma | A medida que a fecha nesta POC |
|---|---|---|
| **V1** Suficiência | SLMs dão conta dos "errands" de linguagem das aplicações agênticas | Acurácia de execução do agente com o SLM especializado × com o LLM de produção, e o contraste com o SLM zero-shot (seção 5) |
| **V2** Adequação operacional | SLMs são mais adequados a sistemas agênticos | Não é medida direta. O paper a sustenta com A3–A7 (p.5–6); aqui entram A3 (tempo e custo de adaptação), A5 (formato), A6 (alocação heterogênea) e A7 (logs como dados). A4 entra pela distribuição de chamadas. |
| **V3** Economia | SLMs são mais econômicos pela virtude do tamanho | Custo por consulta correta, com throughput medido, utilização de 20/50/100% e custo fixo (seção 6.6) |

---

## 2. O workload: o agente e o benchmark

**Paper.**
- A Fig. 1 (p.4) distingue *language model agency* (o LM orquestra as ferramentas) de *code agency* (um controller chama LMs).
- O S1 manda logar as chamadas **não-HCI** do agente (p.9).
- O S3 cita como tarefas típicas *"intent recognition, data extraction, summarization of specific document types, or code generation with respect to tools available to the agent"* (p.9).
- O Apêndice B reserva ao LLM, entre outras coisas, a resolução de erros não estruturados (p.16–17).

**Executamos.** O agente open-source **CHESS**, no fluxo IR → SS → CG, rodando nas perguntas do benchmark **BIRD**.
- É *code agency*: um controller chama LMs em chamadas estreitas, e nenhuma delas conversa com um usuário.
- Tem vários tipos de chamada, incluindo **uma que o paper reserva ao LLM**: o reparo do SQL depois de um erro.

**Call sites** (tipos de chamada de LM do agente):

| Call site | O que faz | Previsão do paper, registrada antes |
|---|---|---|
| escolha da próxima ferramenta | o agente decide o próximo passo | incerta |
| extração de palavras-chave | extração | SLM |
| filtro de coluna | classificação binária por coluna (alto volume) | SLM |
| seleção de tabelas | seleção estruturada | SLM |
| seleção de colunas | seleção estruturada | SLM |
| geração de SQL candidato | geração de código para a ferramenta (o banco) | incerta |
| reparo do SQL após erro ou resultado vazio | *unstructured error resolution* | **LLM** |

**Não são chamadas de LM:** a recuperação de contexto e de entidades. Não entram na conversão.

**Dados:**
- **Logs e treino:** as 1.034 perguntas do BIRD dev que não estão no Mini-Dev, nos 11 bancos do dev.
  - ~200 delas ficam reservadas para **calibração**: piloto, seleção e limiares.
  - As ~834 restantes geram os logs.
  - Perguntas, evidências e gold vêm da revisão de 06/11/2025 do BIRD dev, sobre os bancos de 2024. Duas ressalvas, medidas na auditoria de 01/10/2026:
    - essa revisão **trocou 85 perguntas** em relação à anterior, 21 delas na calibração;
    - o gold dela **não** é o corrigido por especialistas: nos 254 itens do teste com pergunta e evidência idênticas, discorda do gold do Plat-SQL em **18,9%** (48 de 254; IC 95% de 14,6% a 24,2%). Por isso todo veredito é lido no teste, e a calibração serve só ao piloto, à seleção e aos limiares.
- **Teste:** o **Arcwise-Plat-SQL**: **498 perguntas** do Mini-Dev do BIRD, usadas **como estão no arquivo** (pergunta, evidência e SQL gold corrigido).
  - Em ~81 perguntas e ~68 evidências, o texto foi reescrito em relação ao Mini-Dev, e o gold corresponde ao texto reescrito. O schema é o original.
  - As ids 119 e 120 (ausentes do Plat-SQL) ficam fora de treino e de teste.
  - Os números **não são comparáveis** com EX publicado no Mini-Dev.
  - É tocado **uma vez** por configuração congelada.
- **Correspondência treino × teste:**
  - **iguais:** o agente, os 11 bancos e a fonte das perguntas;
  - **diferentes:** as perguntas são disjuntas, e o teste usa o texto e o gabarito do Plat-SQL;
  - **diferença conhecida:** o Mini-Dev foi montado com mistura de dificuldade 30/50/20 (simple/moderate/challenging), então os resultados são **estratificados por dificuldade**.
- **Verdade:** acurácia de execução (EX) do SQL final contra o gold corrigido, medida por um **avaliador próprio**:
  - pareia por `question_id`;
  - tem timeout;
  - executa predição e gold no mesmo momento, o que resolve os golds que dependem da data.

  A fidelidade ao professor é reportada à parte, porque imitar o professor não é acertar.

**Correção do agente, por decisão do autor (30/09/2026).** No CHESS publicado, a geração e o reparo de SQL usam o schema **completo**, e a saída do seletor de schema não chega a eles (issues #31 e #34 do repositório do CHESS). A POC aplica a correção sugerida na issue #34: a geração e o reparo passam a usar o **schema selecionado**. Com isso, todo call site é consequente, como no desenho do paper do CHESS. A correção é declarada no relatório.

**Ajustes no harness do agente,** para não contaminar a comparação:
- nenhum fallback automático para outro modelo;
- re-tentativas por erro de parse limitadas e **contadas no custo**;
- a escolha da próxima ferramenta **logada como call site próprio**;
- parâmetros de geração adaptados ao que cada modelo aceita, **registrados na configuração**.

**Reproduz.** O teste que o Apêndice B não fez: num agente real, quais chamadas um SLM especializado assume.

---

## 3. Papéis e braços

**Paper.** No S1 e no S5 (p.9), o que se loga e o que o SLM aprende a imitar é o LLM que o agente já usa. O professor **é** o LLM a ser substituído.

**Papéis:**
- **LLM de produção = professor.** O LLM generalista que o agente usa.
  - É um **LLM fechado de nível de produção**, acessado pela API paga do próprio fornecedor: o modelo intermediário da linha, que equipes costumam pôr em produção pelo custo, não o topo de fronteira.
  - Os termos do provedor e a permissão com que o autor treina com as saídas ficam registrados na configuração, com link e data. A responsabilidade por eles é de quem roda o experimento.
  - O K1, a calibração e o teste usam a API paga (D25). A autorização verbal do fornecedor para rodar o K1 pela assinatura do autor (v2.3) não foi usada.
  - Critério de escolha: o custo do núcleo inteiro cabe no orçamento com o modelo intermediário e não com o topo da linha, medido em sondagens pagas antes do Estágio 0 (seção 11.2). A configuração registra qual foi.
  - **O que isso muda na leitura.** A pergunta passa a ser se um SLM substitui o modelo que uma equipe de fato põe em produção. Um professor mais fraco baixa o teto do que o SLM aprende e torna a comparação de qualidade mais fácil; um LLM mais barato torna a de custo mais difícil. O relatório diz as duas coisas.
- **Alternativa barata sem treino.** Um generalista open-weight mais barato que o LLM de produção, com o **mesmo orçamento de otimização**: prompt com exemplos (few-shot) e cache.
- **Versão de chamada única.** Text-to-SQL numa chamada só, sem o agente, com o LLM de produção e com a alternativa barata. É "o que se faria sem agente".
- **SLMs candidatos.** Dois modelos saídos da triagem de mesa do S4, dentro de ~10B (WD1), com licença que permite uso comercial e fine-tuning (seção 4).

**Braços do núcleo:**

| Braço | O que responde |
|---|---|
| **B0** LLM de produção no agente | teto de qualidade e custo de referência |
| **B1** Alternativa barata no agente | a alternativa trivial: trocar para um modelo mais barato sem treinar |
| **B2** Chamada única (produção e barata) | vale ter o agente? Fica no núcleo porque é barato (uma chamada por pergunta) e porque, se a chamada única igualar o agente, a conversão por call site perde o objeto |
| **B3** SLM zero-shot no agente | o ganho da especialização (contraste com B4) |
| **B4** SLM especializado em todos os call sites | V1 na forma mais forte desta POC |
| **B5** Alocação por cluster | cada cluster servido pelo motor mais barato que passa na não-inferioridade (seções 4, S6, e 6) |

**Extensões, nesta ordem, cada uma só depois do núcleo fechado:**
1. troca de um cluster por vez;
2. no call site de geração de SQL, par professor × gabarito (o BIRD train tem SQL gold), que separa a fonte do rótulo da capacidade;
3. escalada dinâmica ao LLM de produção quando o SQL falha na execução;
4. decoding restrito ao formato e um segundo generalista aberto sem treino;
5. mesmos bancos × bancos novos (treinar com o BIRD train e testar no mesmo teste), que mede o valor de "conhecer os bancos";
6. uma sonda multi-turn, só de inferência, num benchmark conversacional;
7. um SLM já pronto para text-to-SQL como referência sem treino;
8. um segundo professor open-weight;
9. um braço com o LLM fechado de fronteira (o topo da linha do professor ou de outro fornecedor), aberto a contribuidores (seção 8);
10. rodada zero-shot ampla na calibração (6–8 candidatos da triagem do S4), para testar a B2.

**Regra de conformidade.** Saídas de qualquer modelo cujos termos proíbam treinar com elas ficam numa área separada **não-treinar**, e o pipeline de treino recusa essa área.

---

## 4. O algoritmo de conversão (Seção 6 do paper): S1–S6 executados literalmente

**A regra.** Todos os passos rodam no braço principal, na ordem do paper, e **o resultado de cada um alimenta o seguinte**. A única parte que pode ser cortada é a **volta de re-treino do S6**, e o corte é declarado (seção 7.3). O roteador do S6 nunca é cortado. Um passo que não se aplica a dados públicos ainda **é executado** e tem o efeito registrado; o desvio é declarado. Executar um passo não é fazer ablação dele: a contribuição de cada passo é medida contra alternativas nomeadas (seção 5), ou declarada não testada.

### S1 · Coleta segura de uso

**Paper (p.9).** *"deploying instrumentation to log all non-HCI agent calls, capturing input prompts, output responses, contents of individual tool calls, and optionally latency metrics… encrypted logging pipelines with role-based access controls and anonymize all data with respect to its origins before storage."*

**Executamos.**
- Um logger na interface de chamada, o *listener* da Fig. 1, grava por chamada:
  - prompt;
  - resposta;
  - SQL executado e resultado da execução;
  - latência;
  - tokens de entrada, cache e saída;
  - modelo e versão;
  - id do call site, **oculto do S3**.
- O esquema é neutro entre provedores.
- Há criptografia em repouso, acesso restrito e anonimização de origem.
- O raciocínio interno do professor, quando exposto, fica fora do log (D5).
- O que é logado: as trajetórias do professor (= LLM de produção) nas perguntas de treino.

**Desvio.** Dados públicos, sem usuários reais. Os controles de segurança rodam, mas não têm o que proteger.

### S2 · Curadoria e filtragem

**Paper (p.9).** *"10k-100k examples being sufficient for fine-tuning of small models as a rule of thumb… remove any PII, PHI… can be often automatically paraphrased to obfuscate named entities and numerical details."*

**Executamos:**
- **volume por cluster,** reportado contra a **regra de bolso** de 10k–100k (não é um piso). Os clusters de baixo volume ficam abaixo, e isso é dado sobre a regra;
- **mascaramento de dados sensíveis,** executado, com o nº de detecções reportado;
- **filtro de sucesso** com um sinal disponível em produção, nunca o gabarito: o SQL executa sem erro, o resultado não é vazio e o formato é válido;
- **deduplicação** exata e por quase-duplicata, menos nos call sites do agente (escolha da próxima ferramenta), que levam a amostra do item seguinte;
- **amostra por frequência nos call sites do agente.** Cada passo do agente repete quase sempre a mesma resposta, e a deduplicação exata apagaria a frequência com que o professor dá cada uma: no K1, as 3.336 chamadas da escolha de ferramenta na recuperação de informação viravam 5 linhas. Nesses call sites, as linhas saem de uma amostra que **preserva a frequência de cada par (passo, resposta) do professor**, onde o passo é a posição da chamada na invocação do agente:
  - cada par recebe uma cota proporcional à sua frequência nos logs, arredondada pelo método do maior resto;
  - dentro de cada par, as linhas são sorteadas com a seed `seeds.curation_sample`;
  - cada cluster fica com o mesmo número de linhas que tinha: muda a composição, não o volume do treino;
- **volume que cabe no treino:** depois do filtro e da deduplicação, cada par (pergunta, call site) mantém no máximo N invocações. É uma amostra **uniforme** com seed, que preserva a distribuição das decisões do professor. N é fixado na configuração antes do registro, e o preflight confere que o maior adapter treina dentro da janela da noite. A cobertura antes e depois do corte é reportada: linhas por call site e, no filtro de colunas, tabelas e colunas cobertas por banco e a proporção sim/não. Sem esse corte, o filtro de colunas sozinho levaria de 55 a 113 GPU-horas.

**Desvio.** A paráfrase de entidades e números **não é aplicada**. Em text-to-SQL, os valores e nomes fazem parte da resposta correta, e parafraseá-los quebraria a tarefa. Registrado como achado sobre o S2 em tarefas estruturadas.

### S3 · Clustering de tarefas

**Paper (p.9).** *"Employ unsupervised clustering techniques on the collected prompts and agent actions to identify recurring patterns."*

**Executamos.**
- Clustering não supervisionado sobre prompt + ação, com número de clusters automático e **sem ver o id do call site**.
- **Os clusters descobertos definem as unidades de especialização** de S4 e S5.
- Validação: concordância (ARI) entre clusters e call sites.
  - **ARI ≈ 1:** o S3 é trivial em *code agency*, e isso é reportado assim.
  - **Senão:** o pipeline segue com os clusters descobertos, e o custo do erro de clustering aparece na qualidade final.
- **Atribuição de uma chamada nova a um cluster, em tempo de execução.** Usa **só o que existe antes da resposta**: o prompt, que no reparo já traz o SQL que falhou e a mensagem de erro.
  - Regra: cada chamada vai para o centróide mais próximo, calculado sobre o prompt apenas.
  - A taxa de atribuição correta, contra os clusters do S3, é medida na calibração e reportada.
  - A ação do professor ajuda a **formar** os clusters, mas nunca entra na **atribuição**.

### S4 · Seleção de SLMs

**Paper (p.9).** *"For each identified task, select one or more candidate SLMs. Criteria for selection include the SLM's inherent capabilities (e.g., instruction following, reasoning, context window size), its performance on relevant benchmarks for the task type, its licensing, and its deployment footprint (memory, computational requirements). Models of Section 3.2 serve as good starting candidates."* O texto remete à seção 3.2, mas a lista de modelos está na 3.1 (A1, p.3–4).

**Executamos.**
- **(a) Triagem de mesa documentada.**
  - Parte da lista do próprio paper (A1), nas versões atuais, mais os candidatos atuais dentro de ~10B (WD1).
  - Aplica os quatro critérios, com o resultado de cada candidato numa tabela publicada no relatório:
    1. capacidades: seguir instruções, raciocínio, e janela de contexto ≥ o maior prompt observado no S1 para o cluster;
    2. benchmarks públicos relevantes para o tipo de tarefa;
    3. licença que permite uso comercial e fine-tuning;
    4. footprint: cabe numa GPU de referência.
- **Partir da lista do paper não dá preferência a ela.** A escolha é só pelos critérios.
- **(b)** Saem **2 candidatos** para a checagem zero-shot na calibração, **nunca no teste**.
  - Primeiro, os filtros obrigatórios: licença, janela, footprint e suporte no servidor de inferência.
  - Depois, a ordem é pela **evidência independente no tipo de tarefa** (tool calling, saída estruturada, SQL). Número auto-reportado só desempata.
- **(c)** O melhor segue para o S5. Seguem 2 se o orçamento permitir, como o S5 admite (*"fine-tune the chosen SLMs"*).
- **Desempate pré-registrado:** maior acurácia na avaliação por call site na calibração; empatando, menor footprint.

**Desvio.** O paper pede "one or more" candidatos por tarefa; a POC usa os mesmos 2 candidatos para todos os clusters. A B2 (seção 5) não é testável com 2 candidatos e fica para a extensão 10.

### S5 · Fine-tuning especializado

**Paper (p.9).** *"fine-tune the chosen SLMs… PEFT techniques such as LoRA or QLoRA… knowledge distillation, where the specialist SLM is trained to mimic the outputs of the more powerful generalist LLM."*

**Executamos.**
- Um adaptador eficiente em parâmetros por cluster, sobre a base escolhida no S4, todos servidos juntos.
- **Destilação por sequência:** SFT nas saídas curadas do professor.
- A destilação por logits só entra se professor e aluno compartilharem o tokenizer e o professor expuser logits. Do contrário, fica declarada como não aplicada.
- O tempo e o custo de cada adaptador são registrados. É o *"overnight rather than over weeks"* do A2 (p.5).

### S6 · Iteração e refinamento

**Paper (p.9).** *"One may retrain the SLMs and the router model periodically with new data… returning to step S2 or step S4 as appropriate."* O paper apresenta a iteração como opcional ("One may") e **pressupõe um roteador sem defini-lo**.

**Executamos.**
- **Roteador (nunca cortado):** é **decisão desta POC**, necessária para testar o A6 (sistema heterogêneo). Não é obrigação do texto do S6. A POC usa o roteador mais simples compatível com o paper, uma **política por cluster** (braço B5).
  - A chamada é atribuída ao cluster pela regra do S3 (só o prompt).
  - **Clusters com gabarito por chamada** (geração e reparo de SQL): o motor mais barato cuja avaliação por call site passa na não-inferioridade na calibração, com margem de seleção de 2,5 p.p. e n suficiente (6.4).
  - **Clusters sem gabarito por chamada** (palavras-chave, filtro de colunas, seleção de tabelas e de colunas, escolha de ferramenta): o motor mais barato cuja **concordância com o professor** na calibração atinge a barra pré-registrada (6.4). A barra nunca passa da concordância do professor consigo mesmo. É **proxy**, declarado como tal: só aloca, não sustenta alegação por cluster.
  - **Cluster sem evidência suficiente fica com o LLM de produção.**
  - Um roteador treinado (o "router model" do paper) é extensão.
- **Uma volta do laço (a única parte cortável do S6, declarada se cortada):**
  1. análise de erro na calibração;
  2. volta ao S2 (ajustar o filtro) ou ao S4 (trocar a base) no cluster mais fraco;
  3. um re-treino;
  4. nova avaliação na calibração.

  O teste só é tocado no fim, com tudo congelado.

**Desvio.** O re-treino "periódico, com dados novos ao longo do tempo" não é testável em 2 dias.

---

## 5. Mapa das afirmações: o que confirma, o que refuta, o limite

Cada linha foi fixada antes de qualquer resultado. "Confirma" e "refuta" usam a margem Δ da seção 6. Resultado sem poder é "inconclusivo", não confirmação.

**Alcance de toda linha: esta carga.** Um agente (CHESS), um domínio (SQL), *code agency*, e os mesmos 11 bancos no treino, na calibração e no teste. O relatório repete essa linha no topo do mapa e escreve "(nesta carga)" em cada afirmação.

| Afirmação (paper) | Comparação | Confirma se | Refuta se | Limite do que se conclui |
|---|---|---|---|---|
| **V1 / A1:** SLMs bastam para as chamadas de agentes (p.3–4) | **ponta a ponta** (n = 498): **B4 × B0**, e o contraste B3 × B4; **por call site** (6.2) só nos clusters com gabarito (geração e reparo). O B5 × B0 vai para a linha do A6 | B4 não-inferior a B0 ponta a ponta | B4 abaixo de −Δ ponta a ponta | um agente, um domínio (SQL), *code agency*, os mesmos bancos no treino e no teste; nos clusters sem gabarito não há alegação por cluster, só a concordância com o professor como proxy. O V1 se julga no B4 porque a seleção do B5 na calibração tem pouco poder: um B5 que mandasse quase tudo ao LLM passaria sem nenhum SLM |
| **A4 / A11:** as chamadas são estreitas e as subtarefas simples (p.5, p.7) | fração substituível por **chamada, token e custo** | fração alta também por token e custo | fração alta só por chamada (as baratas) e baixa por custo | idem |
| **Apêndice B:** o LLM fica com "unstructured error resolution" (p.16) | **avaliação por call site** no cluster de reparo: o EX do SQL reparado pelo SLM × pelo LLM, com o mesmo contexto | o SLM perde no reparo | o SLM é não-inferior no reparo (a partição é conservadora) | um call site de reparo, **decidido só pelo reparo**; a rotina aparece como concordância com o professor, proxy sem efeito no veredito (D15); sem poder, "inconclusivo, com o poder"; com menos de `min_calls` chamadas de reparo, "inconclusivo" por desenho (D17) |
| **A5:** formato único com SLM treinado é preferível (p.6) | validade de formato por call site: B4 × B0 | B4 ≥ B0 − 1 p.p. em todo call site, sem truque de decoding | B4 mais de 1 p.p. abaixo do B0 num call site com chamadas suficientes (`min_calls`) nos dois braços | os formatos deste agente; abaixo de `min_calls`, descritivo |
| **A6:** sistemas heterogêneos (p.6) | B5 × B4 × B0 × B1 | B5 não-inferior a B0 e mais barato que o melhor sem treino, **na menor utilização** (o pior caso do SLM) | B5 não vence o melhor braço sem treino **nem na maior utilização** | política por cluster desenhada por nós; o paper diz "can be" e admite sistema só de SLMs (Fig. 1). Fora das duas bordas, "depende da utilização", com o ponto de virada. Se o B5 não alocou nada a um SLM, "não testável" |
| **A7:** os logs do agente viram dados (p.6) | B4 treinado nos logs curados do professor (+ extensão 2) | logs ≈ gabarito | gabarito ≫ logs | professor aberto |
| **V3 / A2:** SLM de 7B é 10–30× mais barato "in latency, energy consumption, and FLOPs" que LLM de 70–175B (p.4) | razão de custo por consulta correta (melhor braço sem treino que passa em V1 ÷ braço com SLM que passa em V1), com IC de 95% por bootstrap pareado sobre as perguntas | **atinge a barra do paper** se o limite inferior ≥ 3; **mais barato, abaixo da barra** se o limite inferior está entre 1 e 3 | o limite superior ≤ 1 (o SLM não é mais barato) | a medida é custo em dólar por consulta correta, **não** o 10–30× de FLOPs; preço de mercado do container inteiro. Confirmação lida na menor utilização, refutação na maior; entre as duas, "depende da utilização", com o ponto de virada; o resto, "inconclusivo" |
| **AV2 / CA3–CA4:** a escala centralizada pode ser mais barata (p.7–8) | o mesmo, contra B1 com cache, a 20/50/100% de utilização e com custo fixo | — | B1 com cache ≤ SLM por consulta correta **também na maior utilização** (vitória da AV2) | idem; entre as bordas, "depende da utilização" |
| **A2 (fine-tuning agility) / A3:** adaptar é rápido e barato (p.5) | tempo e custo por adaptador; o registro de esforço | — | — | medida descritiva |
| **B2:** benchmarks generalistas guiam mal a seleção (p.8) | **não testável no núcleo**: com 2 candidatos, comparar rankings não é informativo. Na extensão 10, rodada zero-shot ampla (6–8 candidatos) | (extensão 10) os rankings divergem | (extensão 10) os rankings coincidem | só com a extensão 10 |
| **S3:** o clustering descobre as tarefas (p.9) | ARI clusters × call sites | — | — | em *code agency* tende a ser trivial |
| **AV1:** LLM da mesma geração sempre vence (disputa a V2, p.7) | B0 × B4 | — | — | nossos modelos **não** são "da mesma geração" no sentido do paper; não é teste direto da AV1 |

**Fração substituível.**
- É operacional e sem oráculo: a maior fração de chamadas, tokens e custo servida por SLM no B5 com a não-inferioridade satisfeita.
- O teto de oráculo aparece à parte, só como referência.
- **Não é comparável** às estimativas de 60/40/70% do Apêndice B. Aquelas são frações por papel em agentes inteiros, e um deles, o Cradle, é um agente de screenshots.
- Conta **só os clusters que o B5 atribuiu ao SLM**, o que a torna conservadora.

**Contribuição de cada passo (D8).** O que é medido no núcleo, e o que é declarado não testado:

| Passo | Comparação no núcleo | Se não houver |
|---|---|---|
| S1 (coleta) | — | **não testado** como contribuição: sem logs não há especialização; volume e custo reportados |
| S2 (curadoria) | efeito do mascaramento e taxa de aprovação do filtro, descritivos | **não testado** como contribuição; filtrado × não filtrado é extensão |
| S3 (clustering) | ARI e taxa de atribuição | contribuição **não testada**; se ARI ≈ 1, trivial |
| S4 (seleção) | triagem documentada pelos 4 critérios; zero-shot dos 2 candidatos na calibração | contribuição **não testada** no núcleo (a B2 fica na extensão 10) |
| S5 (especialização) | **B3 × B4** (zero-shot × especializado), ponta a ponta e por call site | — |
| S6 (roteador e iteração) | **B4 × B5** (tudo em SLM × alocação); a volta de re-treino: calibração antes × depois | se a volta for cortada: roteador medido, iteração **não testada** |

---

## 6. Protocolo de medição

Tudo aqui é fixado **antes** de qualquer resultado no teste.

### 6.1 Pré-registro e registro do teste
- **Antes de tocar no teste,** publica-se o hash de:
  - esta spec;
  - a configuração (modelos por papel, provedores, parâmetros, seeds);
  - as listas de IDs de calibração e de teste;
  - a margem Δ e as regras de veredito (o código de análise que as aplica entra no hash).
- **Estágio 0, antes do piloto.** A configuração com todas as regras de veredito desta spec é publicada **antes de o piloto ser lido**. Depois do piloto, só entram valores que uma regra já fixada calcula: a barra de concordância, o SLO, o k do B1. O código de análise que aplica as regras está no mesmo commit do Estágio 0 e não muda até o pré-registro; uma mudança nele só vale para um defeito, e entra na tabela de desvios, que o relatório imprime.
- **Carimbo independente.** A data do git é escolhida por quem commita. Por isso o hash do Estágio 0 e o do pré-registro recebem um carimbo de tempo de terceiros, e o `main` do repositório não aceita force-push.
- **Registro do teste:** cada configuração é avaliada uma vez, e todas as avaliações feitas são reportadas.
  - **A intenção é publicada antes da primeira pergunta.** Uma execução no teste que não consegue publicar a sua intenção não começa.
  - **Só execuções concluídas contam.** Duas execuções concluídas da mesma configuração, sob o mesmo registro, deixam as comparações daquele braço sem veredito. Uma execução que não terminou (queda de rede) é listada e pode ser refeita.
  - **Registrar de novo** só vale para um defeito documentado. O defeito entra numa tabela de desvios, que o relatório imprime, e as execuções do registro anterior aparecem como substituídas.

### 6.2 Unidades
- **Pergunta:** para acurácia (EX) e custo.
- **Chamada:** para formato e fração substituível.
- **Chamada com o contexto do professor (avaliação por call site).** Cada call site é avaliado com as mesmas entradas que o LLM de produção recebeu na execução do B0, e o SLM responde no lugar dele.
  - A saída é comparada com o gabarito quando existe: o EX do SQL gerado ou reparado.
  - Quando não existe gabarito, é comparada com a saída do professor, e isso é reportado como **fidelidade**, não como acerto.
  - É a base das conclusões por cluster. As conclusões ponta a ponta vêm das execuções completas.
- **Cluster:** para a alocação.

### 6.3 Métricas, por braço e por dificuldade
- acurácia de execução (EX);
- validade de formato por call site;
- **custo por consulta correta**;
- latência p50 e p95;
- fração substituível (chamada, token, custo);
- tempo e custo por adaptador;
- registro de esforço (6.8).

### 6.4 Estatística
- **Margem: Δ = 5 p.p., fixa.** É a perda de EX que esta POC aceita chamar de "sem perder qualidade", decidida antes de qualquer dado. Uma margem não pode depender do que o estudo consegue detectar.
- **Piloto:** 50 perguntas da calibração, sorteadas com seed **na mistura de dificuldade do teste** (15 simples, 25 moderadas, 10 difíceis). A calibração tem 67% de perguntas simples (134 de 200, pelos rótulos da revisão que os splits usam) e o teste, 30%.
  - O piloto mede d, a discordância pareada entre o SLM zero-shot e o LLM de produção.
  - O d serve só para o **poder planejado** a n = 498, reportado antes do teste.
  - O piloto também dá a projeção de tempo e de gasto (7.1).
- **Não-inferioridade:** IC unilateral por bootstrap pareado, com a pergunta como unidade.
- **Alegações conjuntivas** ("substitui em todos os clusters de rotina") exigem que todos os testes passem, sem correção de Holm, e o poder conjunto é reportado.
- **"Inconclusivo"** conta como não confirmado, e é reportado **com o poder**, para não ser lido como refutação. O relatório mostra o IC de cada comparação: o limite inferior é a maior perda que os dados ainda admitem.
- **Seleção na calibração** (a alocação do B5) usa margem de 2,5 p.p., metade de Δ, para não escolher motores que estão no limite. Um cluster precisa de pelo menos `min_calls` chamadas na calibração para contar como evidência.
- **Barra de concordância** (clusters sem gabarito, no B5): por call site, **min(95%, A − 2 p.p.)**, onde A é a concordância do professor consigo mesmo.
  - A é medida reexecutando o professor nas chamadas do piloto. Um modelo via API não repete a própria saída nem com temperatura 0, e uma barra acima de A seria inalcançável para qualquer motor.
  - A concordância é definida por call site (lista igual, JSON igual, decisão igual). A regra é fixada no pré-registro, e A é reportada por call site e por dificuldade.
  - A barra mede reprodutibilidade, não acerto: ela só aloca. Se trocar essas chamadas preserva o acerto, isso é julgado ponta a ponta (B5 × B0 no teste).
- **A seleção do B5 roda numa calibração mais fácil que o teste.** Ela é reportada por dificuldade. Uma seleção errada aparece no teste como o B5 falhando contra o B0: custa uma confirmação do A6, e não produz uma confirmação falsa.
- **Conclusões por cluster** só existem nos clusters com gabarito (geração e reparo). Nos demais, a alegação é **só ponta a ponta** (B5 × B0 no teste).
  - A margem é a mesma, Δ = 5 p.p., e o poder de cada conclusão é reportado.
  - No B5, um cluster sem evidência suficiente na calibração **fica com o LLM de produção**.
  - A unidade de reamostragem continua sendo a pergunta, agrupando as chamadas dela.

### 6.5 Roteador e fração substituível
- O roteador usa só informação disponível em tempo de execução: o cluster atribuído pelo **prompt** (regra do S3) e a política escolhida na calibração. A resposta do professor nunca entra na decisão.
- Qualquer roteador por escore (extensão) calibra o limiar na calibração, com perda binária.

### 6.6 Custo
- **Modelos via API:** o `usage` de cada chamada (entrada, cache, saída) × a tabela de preços oficial, datada na configuração.
  - As variantes de preço (sem cache, com desconto de lote) são **recalculadas a partir do mesmo `usage`**, sem rodar de novo.
  - Re-tentativas entram.
- **SLM:**
  - custo por pergunta = preço/hora **do container inteiro** (GPU, CPU e memória, como o provedor cobra) ÷ (perguntas por hora sustentadas dentro do p95 × utilização), a **20, 50 e 100%**;
  - **o limite de p95** é o mais estrito entre uma referência externa e o p95 por chamada do LLM de produção medido no piloto. O SLM tem de responder pelo menos tão rápido quanto a API que substitui. O valor é lido antes de qualquer teste de carga;
  - **a utilização que decide:** uma confirmação só vale se valer a 20% (o pior caso do SLM), e uma refutação só vale se valer a 100% (o melhor caso). Entre as duas, o veredito é "depende da utilização", com o ponto de virada;
  - a razão de custo por consulta correta leva um IC de 95% por bootstrap pareado sobre as perguntas (seção 5, linha V3);
  - o throughput é medido por um **teste de carga que reproduz as chamadas reais do agente**, numa GPU alugada com cobrança por segundo e com cache de prefixo ligado;
  - o custo fixo (horas de engenharia e re-treinos) entra no payback em três volumes de referência.
- **Opcional:** uma medição no dispositivo de consumo do autor (WD1), reportada à parte.
- **Extensão:** a estimativa do custo em LLMs fechados, repreçando as contagens de token, rotulada como estimativa e sem alegação de qualidade.

### 6.7 Latência (descritiva)
- p50 e p95 por braço, como medidos. Nenhum veredito depende deles.
- Os braços via API e os servidos em GPU própria não rodam sob o mesmo perfil de carga, e isso é dito no relatório.

### 6.8 Registro de esforço, por passo
- horas humanas;
- horas de GPU;
- gasto de API;
- o que rodou sozinho e o que exigiu julgamento;
- o que mudaria numa segunda tarefa.

O tempo de construir o harness fica **separado** do tempo de conversão.

---

## 7. Núcleo de 2 dias, pré-condições, cortes e fallback

### 7.1 Pré-condições (manhã do Dia 1)

Cada uma com a ação de corte correspondente:

| Pré-condição | Se falhar |
|---|---|
| O agente roda uma pergunta ponta a ponta em ≤3 h | usar um controller equivalente: os mesmos call sites, com os mesmos prompts, a mesma ordem e o mesmo fluxo de dados, e o loop de reparo. O relatório declara qual foi usado. Se nem isso rodar até o fim da manhã, vai para o **fallback** (7.4). |
| O conjunto de call sites observado nos logs de treino e nas rodadas de calibração está registrado (id gravado em cada chamada) | corrigir o harness antes de seguir |
| Os IDs do Mini-Dev casam com o dev, e o gabarito corrigido está acessível | corrigir o mapeamento; sem gabarito, não há teste |
| Os termos do provedor do professor e a permissão do autor para treinar com as saídas estão registrados, com link e data (D6) | não começar o K1: sem esse registro, nenhuma saída do professor vira dado de treino |
| Cada motor responde a uma chamada real com os parâmetros configurados, em toda temperatura dos call sites: HTTP 200, texto, `usage`, parada normal (não por limite de tokens) e o raciocínio no estado configurado | corrigir a configuração; nenhum gasto do experimento antes disso |
| Um smoke de 2 perguntas por braço confere `usage`, tokens em cache, motivo de parada e formato | corrigir a configuração |
| O provedor, a quantização e o checkpoint de cada modelo via API estão fixados e registrados | fixar antes de qualquer execução |
| O gasto e o tempo do piloto, projetados para o núcleo (segundos por pergunta, taxa de cache, custo), cabem no teto e nas fases de 7.3 | cortar extensões e reduzir o piloto antes de tocar o núcleo; depois, os cortes de 7.3 |
| O throughput e o tempo de treino medidos confirmam o cronograma | aplicar os cortes de 7.3 |

**Checagem durante o teste (não é pré-condição).** Nas rodadas de teste do Dia 2, uma asserção automática compara o id de cada chamada com o conjunto registrado. Se aparecer um call site fora do conjunto, a configuração é interrompida, sinalizada, e o caso vai ao relatório.

### 7.2 Núcleo (tudo tem de rodar para a POC valer)

| # | Item | Critério de aceite |
|---|---|---|
| K1 | Logs do professor nas perguntas de treino, em todos os call sites | ≥90% das perguntas com trajetória completa; volume por call site registrado |
| K2 | B0, B1, B2 e B3 no teste | as 498 perguntas avaliadas; custo e p95 medidos |
| K3 | S2 → S3 → S4 → S5: os adaptadores treinados | treino converge; formato válido ≥95% na calibração |
| K4 | B4 e B5 no teste, com o roteador do S6 (depois da volta de re-treino, ou sem ela se cortada, declarado), e a avaliação por call site | as 498 perguntas; custo por consulta correta; n e poder por cluster |
| K5 | O relatório (seção 8), incluindo os negativos, o poder e o registro do teste | todos os itens da seção 8 |

### 7.3 Cronograma e cortes

| | Manhã | Tarde / noite |
|---|---|---|
| **Dia 1** | Estágio 0 (6.1), pré-condições (7.1), piloto (com a escolha do S4, que o B3 do piloto usa), projeção de tempo e gasto | K1 (logs), a escolha do k do B1, S2 e S3; disparar os treinos do S5 para rodar à noite |
| **Dia 2** | S6 (uma volta), o pré-registro, e K2 e K4 no teste | custo, estatística, relatório |

- **O pré-registro vem depois do S6 e antes de qualquer pergunta do teste.**
  - Ele registra a configuração final, e ela nomeia o que os braços usam: a escolha do S4, os centróides, os adaptadores e a alocação. Tudo isso só existe depois do treino.
  - Os exemplos do B1 saem dos logs de treino, então a escolha do seu k (6.4) também vem depois do K1.
  - As regras de veredito estão publicadas e carimbadas desde o Estágio 0. Entre o Estágio 0 e o pré-registro só mudam esses fatos, os valores que uma regra já fixada calcula e as mudanças declaradas em `prereg/DEVIATIONS.md` (seção 11.4), e a diferença entre os dois commits é pública.
- **Os dias não precisam ser consecutivos** (D26). O projeto pode pausar entre fases enquanto o orçamento da fase seguinte não está garantido: depois do piloto e da projeção, antes do K1, e antes do teste. A ordem desta tabela e o pré-registro antes da primeira pergunta do teste não mudam.
- **O K1 roda pela API paga** (D25), como a calibração e o teste: as mesmas chamadas do professor, com os mesmos parâmetros, e o log de cada uma com o `usage` da API. Nenhum veredito lê o custo nem a latência dele; o custo entra só, descritivo, na linha do S1.
  - O limite de taxa da API pausa o K1, que é retomado de onde parou. O K1 pode levar várias sessões, com mais de uma chave de API; é uma execução só, e o manifesto registra cada sessão (início, fim, commit e número de workers) e as chamadas que uma sessão interrompida descartou.
  - O registrado rodou assim: 834 perguntas do treino, 82.403 chamadas registradas, sete sessões em 09/11/2026, duas chaves de API, sem a API de lotes.
- **Se o tempo ou o orçamento apertarem,** cortam-se as extensões na ordem inversa da lista, e depois a volta de re-treino do S6 (declarada; o K4 roda sem ela).
- **Nunca se cortam:**
  - K2 (a comparação com o caminho sem treino);
  - K5 (o relatório);
  - o roteador do S6 (B5);
  - a avaliação por call site.

### 7.4 Fallback: um teste mais estreito, declarado como tal

Se o agente não rodar, a POC vira um teste de text-to-SQL de **chamada única**: LLM de produção × alternativa barata × SLM especializado. Ela **não** alega testar a conversão de um agente.

| Continua testável | Deixa de ser testável |
|---|---|
| V1 (numa tarefa única) | A4/A11 (a distribuição de chamadas num agente) |
| A5 (formato) | a partição do Apêndice B (o reparo) |
| A7 (logs de chamada única como dados) | A6 (a alocação heterogênea por call site) |
| V3/AV2 (custo por consulta correta) | S3 (clustering) |
| | a fração substituível por tipo de chamada |

---

## 8. Entregáveis

1. **Repositório público:**
   - código;
   - configuração (onde os modelos e provedores são nomeados);
   - o hash do pré-registro;
   - o registro do teste;
   - os logs agregados.
2. **Relatório:**
   - o gráfico principal: EX × custo por consulta correta, com B0–B5;
   - o **mapa da seção 5 preenchido**: confirma, refuta ou inconclusivo, com o poder;
   - a tabela S1–S6: o que cada passo fez, custou e mudou;
   - a **tabela da triagem do S4**: candidatos × os 4 critérios do paper, com o resultado de cada um;
   - a fração substituível por chamada, token e custo;
   - a análise dos erros do SLM;
   - as limitações;
   - uma seção de **referências externas não comparáveis**: resultados publicados de modelos nas mesmas perguntas ou no mesmo benchmark, obtidos com outro harness, outra versão ou outro gabarito, sempre rotulados assim.
3. **Pacote para contribuidores** (produzido **depois do núcleo**, fora dos 2 dias):
   - um comando por braço extra (extensões 8 e 9);
   - IDs, commit e parâmetros fixados;
   - os artefatos exigidos: logs brutos com os identificadores de requisição e o `usage` de cada chamada;
   - a atribuição a quem rodou.

   A regra de conformidade (seção 3) vale para qualquer contribuição.
4. **Envio aos autores** pelo canal que o próprio paper abriu para contribuições e críticas (p.1 e p.9), que eles se comprometem a publicar.

Os textos finais (relatório, posts) são escritos pelo autor. As sessões de desenvolvimento entregam estrutura, código e revisão.

---

## 9. Fora de escopo

| Item | Razão |
|---|---|
| A2 (parameter and embedding space utilization) | exige instrumentação interna dos modelos |
| A3 (democratização) | não testável numa POC |
| A8 (arquitetura por tamanho) e A10 (compute em inferência) | experimentos à parte |
| A12, A13, AV3, B1, B3 | tendências de mercado ou de adoção |
| Agentes conversacionais inteiros | o paper deixa esse terreno ao LLM (Apêndice B); só a sonda de inferência como extensão |
| Re-treino periódico ao longo do tempo | não cabe em 2 dias |
| Dados reais, PII real, drift real, velocidade de uma segunda conversão | fora de uma POC pública com dados de benchmark |
| Modelos de visão-linguagem, afirmações ambientais | sem instrumentação para medir |
| Outros domínios e idiomas | o mesmo harness serve para uma segunda tarefa, como trabalho futuro |

---

## 10. Regras e decisões

### Regras
- **Dados:** só dados e código públicos, com licença que permite este uso. Nenhum dado privado.
- **O teste** não entra em treino, seleção nem calibração, em nenhum braço.
- **Saídas proibidas para treino:** as de qualquer modelo cujos termos proíbam treinar com elas nunca viram alvo de treino, nem filtro, nem rótulo (área não-treinar, seção 3).
- **Projeto:** público, anterior a qualquer contrato e de autoria única.
- **Nível:** esta spec não nomeia modelos, provedores nem bibliotecas; isso vai para a configuração (exceção: o agente e o benchmark, que são o objeto).

### Decisões fixadas

| # | Decisão |
|---|---|
| D1 | Workload: o agente CHESS nas perguntas do BIRD. Logs no dev fora do Mini-Dev; teste no Arcwise-Plat-SQL (498, usado como está no arquivo) |
| D2 | Um workload e um benchmark; sem suíte multi-tarefa |
| D3 | Protocolo fixado antes, **com** margem de não-inferioridade pré-registrada (6.4 e D16). Curvas e fronteiras continuam sendo reportadas |
| D4 | Papéis abstratos, com a escolha concreta na configuração |
| D5 | O raciocínio interno do professor fica fora dos logs |
| D6 | LLM de produção = professor: um LLM fechado de nível de produção, pela API paga do fornecedor, o K1 inclusive (D25); os termos do provedor e a permissão do autor para treinar com as saídas ficam registrados na configuração, com link e data (autor, 14/10/2026; até a v2.1, um open-weight) |
| D7 | Esquema de log neutro entre provedores, com modelo e versão em cada registro |
| D8 | A contribuição de cada passo é medida contra alternativas nomeadas (seção 5 e extensões), nunca "tirando o passo" |
| D9 | Resultados estratificados por dificuldade, com todas as categorias reportadas |
| D10 | No núcleo, o único LLM fechado é o professor (D6); a alternativa barata e os SLMs são open-weight. O braço com o fechado de fronteira é extensão aberta a contribuidores (autor, 14/10/2026; até a v2.1, nenhum fechado no núcleo) |
| D11 | O fallback de chamada única é declarado como teste mais estreito (7.4) |
| D12 | S4: triagem de mesa documentada pelos 4 critérios do paper, partindo da lista dele (sem preferência por ela); 2 candidatos no zero-shot; 1 (ou 2) no fine-tuning; desempate pré-registrado |
| D13 | O CHESS é corrigido para que a geração e o reparo usem o schema selecionado (issue #34 do CHESS), declarado no relatório (autor, 30/09/2026) |
| D14 | O teste é o Arcwise-Plat-SQL com 498 perguntas, usado como está no arquivo; as ids 119 e 120 ficam fora de treino e de teste; não comparável com o EX publicado no Mini-Dev (autor, 30/09/2026) |
| D15 | Nos clusters sem gabarito por chamada, o B5 escolhe pela concordância com o professor (a barra da D17), declarada como proxy; as alegações nesses clusters são só ponta a ponta (autor, 30/09/2026) |
| D16 | Margem de não-inferioridade fixa, Δ = 5 p.p. (2,5 p.p. na seleção); o piloto só dá o poder planejado (autor, 01/10/2026) |
| D17 | A barra de concordância é min(95%, concordância do professor consigo mesmo − 2 p.p.), por call site; o Apêndice B se decide só pelo reparo, e com menos de `min_calls` chamadas de reparo é "inconclusivo" por desenho (autor, 01/10/2026; o piso, 10/11/2026) |
| D18 | O V1 se julga no B4; o B5 pertence ao A6 (autor, 01/10/2026) |
| D19 | Custo: razão com IC, três leituras (atinge 3×, mais barato abaixo de 3×, não é mais barato), confirmação a 20% de utilização e refutação a 100%, preço do container inteiro, e o limite de p95 pela regra da 6.6 (autor, 01/10/2026) |
| D20 | Cada LLM via API roda como o fornecedor o entrega, com o raciocínio explícito na configuração; provedor, quantização e checkpoint fixados; uma resposta cortada por limite de tokens é registrada como tal (autor, 01/10/2026) |
| D21 | Volume de treino limitado por (pergunta, call site), por amostra uniforme com seed, com a cobertura reportada; nos call sites do agente, a deduplicação exata dá lugar a uma amostra que preserva a frequência de cada par (passo, resposta) do professor, com o mesmo número de linhas que o cluster tinha (autor, 01/10/2026; a amostra do agente, 10/11/2026) |
| D22 | Registro do teste: só execuções concluídas contam; registrar de novo exige defeito documentado; Estágio 0 e carimbo de tempo independente (autor, 01/10/2026) |
| D23 | O few-shot adicional do B1 (k ∈ {0, 3}) é escolhido no piloto por uma regra fixada antes: k = 3 só se o limite inferior unilateral de 95% de EX_k3 − EX_k0 (bootstrap pareado, a pergunta como unidade) ficar acima de zero, com o EX ponta a ponta nas perguntas do piloto, de duas execuções do próprio B1 no agente, uma com k = 0 e outra com k = 3 (autor, 01/10/2026; a unidade, 10/11/2026: antes, o EX por chamada nos call sites com gabarito de duas réplicas da execução do professor) |
| D24 | Objetivo e restrição: o objetivo é validar a tese do paper; a restrição é o orçamento. Toda correção é a menor que fecha o achado (autor, 01/10/2026) |
| D25 | O K1 roda pela API paga, como a calibração, que dá o SLO, e o teste: em sessões retomadas de uma execução só, com mais de uma chave de API se preciso, e o manifesto registra cada sessão. Nenhum veredito lê o custo nem a latência do K1. A autorização verbal do fornecedor para o K1 pela assinatura do autor (v2.3) não foi usada (autor, 14/10/2026; a assinatura, 21/10/2026; a API paga, 10/11/2026) |
| D26 | O núcleo roda nas fases de 7.3, na ordem dela, em dias não necessariamente consecutivos: o projeto pausa entre fases enquanto o orçamento da seguinte não está garantido (autor, 14/10/2026) |

### Decisões em configuração, fechadas antes da leitura zero-shot do piloto
- modelos por papel e a reserva operacional;
- provedor fixado;
- GPU de referência;
- teto de gasto;
- parâmetros de geração e de raciocínio;
- seeds.

---

## 11. O que mudou da v1 e por quê

| Problema da v1 | Onde está a correção na v2 |
|---|---|
| Treino e teste vinham de agentes diferentes (logs de um dataset aberto, teste no BFCL) | seção 2 e D1 |
| Não havia alternativa sem treino | B1 e B2 (seção 3) |
| Roteador por "chamada inválida" e fração substituível dependente de oráculo | S6, 5 e 6.5 |
| "Empate dentro do IC" usado como equivalência | 6.4 e D3 |
| A ablação "tira um de cada vez" decidia por construção | D8 e seção 5 |
| O escopo não cabia no prazo | seção 7 |

**Correções de fidelidade ao paper aplicadas:**
- o paper afirma SLM > LLM em vários pontos (p.4, p.8), não só no formato;
- 10k–100k é "regra de bolso", não piso (p.9);
- o 10–30× é latência, energia e FLOPs de 7B contra 70–175B (p.4);
- *"overnight rather than over weeks"* está no A2 (p.5);
- a V2 é sustentada por A3–A7 (p.5–6), e a AV1 disputa a V2 com modelos "da mesma geração" (p.7);
- o "ought" é atribuído "to many", e o paper não faz recomendação (p.2–3);
- o A6 diz "can be", com o LLM na raiz, e admite sistema só de SLMs (Fig. 1);
- a fração substituível não é comparável ao Apêndice B;
- o SmolLM2 começa em 125M parâmetros (p.3);
- a regra de dados foi reescrita sem a contradição com o uso de benchmark público;
- as decisões de configuração fecham antes da leitura zero-shot.

### 11.1 O que mudou na v2.1 (01/10/2026)

Antes de qualquer execução paga, o desenho passou por uma auditoria de validade: cada passo contra os modos de falha publicados e o padrão-ouro de cada um. As correções abaixo são as que evitam um veredito errado ou vazio. O resto virou linha de limitação no relatório.

| Problema da v2 | Onde está a correção na v2.1 |
|---|---|
| A margem Δ saía da discordância do piloto: media o que o estudo detecta, não a perda aceitável, e passava do teto com d > 0,20 | 6.4 e D16 |
| A barra de 95% de concordância podia ficar acima da concordância do professor consigo mesmo | 6.4, S6 e D17 |
| O V1 confirmava com "B4 ou B5", e o B5 pode ser quase todo LLM | seção 5 e D18 |
| O V3 refutava com o SLM 2× mais barato; nenhuma utilização decidia; o preço contava só a GPU; o limite de p95 estava em aberto | seção 5, 6.6 e D19 |
| O A5 refutava com qualquer diferença de formato | seção 5 |
| O raciocínio dos LLMs não era configurado, e uma resposta cortada contava como erro do modelo; provedor não fixado | 7.1 e D20 |
| O treino sobre todas as chamadas do filtro de colunas não cabia em 2 dias | S2 e D21 |
| Uma execução interrompida já contava como segunda execução; a data do registro dependia só do git | 6.1 e D22 |
| O few-shot do B1 seria fixado sem dado | D23 |
| O pré-registro estava na manhã do Dia 1, antes de existir o que a configuração final nomeia (os adaptadores, a alocação, o k do B1) | 7.3 |
| O piloto era mais fácil que o teste | 6.4 |
| Faltava dizer que a revisão de 2025 do BIRD dev trocou 85 perguntas e que o gold dela discorda do corrigido em 18,9% | seção 2 |
| O mapa não dizia o alcance | seção 5 |
| "Latência justa" prometia um perfil de carga igual, que API e GPU própria não têm | 6.7 |

### 11.2 O que mudou na v2.2 (14/10/2026)

Antes do Estágio 0, sondagens pagas mediram o custo do professor no agente. Foram 5 perguntas do treino, nenhuma da calibração nem do teste. Essas execuções não são reaproveitadas: o K1 responde as mesmas perguntas de novo, como responde as outras. O professor open-weight da v2.1 tinha dado lugar a um fechado de fronteira, e esse não cabia no orçamento. O intermediário da mesma linha acertou as mesmas 5 perguntas por cerca de 60% do custo, e o K1 em lote custa cerca de metade disso.

| Problema da v2.1 | Onde está a correção na v2.2 |
|---|---|
| O professor fechado escolhido não cabia no orçamento; o open-weight tinha sido descartado pelo autor | seção 3 e D6: o fechado de nível de produção |
| A D10 proibia LLM fechado no núcleo | D10: só o professor |
| O K1 sozinho era o maior gasto do núcleo | 7.3 e D25: o K1 em lote, pela metade do preço |
| O orçamento do núcleo não está todo garantido antes do primeiro gasto | 7.3 e D26: fases com pausa entre elas, na mesma ordem |

### 11.3 O que mudou na v2.3 (21/10/2026)

O fornecedor negou créditos de API e autorizou verbalmente, só para este projeto, que o K1 rode pela assinatura do autor. Antes do Estágio 0, o autor mediu o que isso muda, de novo só em perguntas do treino. Essas execuções também não são reaproveitadas: o K1 responde as mesmas perguntas de novo.

- **O que chega ao modelo.** Um proxy local gravou a requisição do Claude Code. O prompt do CHESS chega idêntico, byte a byte. Com tudo o que se desliga desligado, sobram a linha "You are a Claude agent, built on Anthropic's Claude Agent SDK." como system prompt, um bloco de ambiente com a data e um lembrete com o e-mail da conta: 518 a 541 tokens de entrada a mais por chamada. `max_tokens`, o esforço e o raciocínio adaptativo são os da configuração.
- **O efeito nas respostas.** Nas 5 perguntas das sondagens da v2.2, o Claude Code acertou as 5, como as duas execuções pela API. Nas chamadas com o mesmo prompt, a decisão de cada uma concorda com a API tanto quanto a API concorda consigo mesma: 97,6% a 98,8% no `filter_column`, contra 98,7% entre as duas execuções pela API, e 100% no `agent_ir` e no `agent_cg`.
- **Uma diferença.** Em 94 chamadas do `agent_ss`, uma respondeu fora do formato do CHESS, com uma chamada de ferramenta em JSON; a pergunta seguiu sem a seleção de esquema e acertou mesmo assim. Pela API foram 0 em 40 chamadas do `agent_ss` e em 1.050 no total. O relatório conta essas falhas no K1.
- **Sem cache.** O Claude Code põe o ponto de cache no fim da mensagem, e cada prompt do CHESS é único: cada chamada gravava o prompt inteiro no cache e quase nunca o lia. Sem cache, o K1 gasta cerca de metade do limite de uso por chamada.

| Problema da v2.2 | Onde está a correção na v2.3 |
|---|---|
| O orçamento não cobria o K1 nem pela metade do preço | 7.3 e D25: o K1 pela assinatura do autor |
| O Claude Code acrescenta contexto a cada chamada | 7.3 e esta seção: medido, e o log guarda só o prompt do CHESS |
| O limite de uso da assinatura interrompe execuções longas | 7.3: o K1 pausa e continua sozinho |

### 11.4 O que mudou depois do Estágio 0 (v2.4, 10/11/2026)

O Estágio 0 (23/10/2026) publicou a configuração e as regras de veredito. Depois dele, cada mudança que pode alterar um resultado ou a leitura dele é declarada em `prereg/DEVIATIONS.md`, com a data e o motivo, e cada item abaixo diz onde está. Esta versão alinha a spec ao que rodou: onde a mudança só conflitava com o texto, muda o texto. Tudo vem antes do pré-registro, e a diferença contra o commit do Estágio 0 continua pública.

**Mudanças nesta versão:**
- **O K1 pela API paga** (seção 3, 7.3, D6 e D25). O K1 rodou pela API paga, não pela assinatura, numa execução só retomada em sete sessões no mesmo dia (09/11/2026), com duas chaves de API: 834 perguntas do treino e 82.403 chamadas, todas registradas com o `usage` da API. A autorização da v2.3 não foi usada. Os logs que os SLMs aprendem, portanto, não têm o contexto de ~530 tokens que o Claude Code acrescentava (seção 11.3) e chegaram ao modelo pelo mesmo caminho da calibração e do teste. A resposta fora do formato que a seção 11.3 viu no Claude Code também aparece pela API: 3 das 9.167 chamadas de escolha de ferramenta do K1, contadas no desvio do patch 16 (abaixo).
- **A unidade da regra do k do B1** (D23). A regra mantém a forma (k = 3 só se o limite inferior unilateral de 95% da diferença, por bootstrap pareado, ficar acima de zero), mas passa do EX por chamada em duas réplicas da execução do professor ao EX ponta a ponta nas perguntas do piloto, de duas execuções do próprio B1. A mudança foi decidida depois de ler o piloto, e está declarada assim em `prereg/DEVIATIONS.md` (10/11/2026), com o código de análise que a aplica. Motivo: uma réplica dá a cada chamada o contexto do professor e não vê o agente parar antes do SQL. Por chamada, a regra escolhia k = 0 (EX 0,519 com k = 0 contra 0,500 com k = 3, limite inferior −0,077). Ponta a ponta, com k = 0, 31 das 50 perguntas terminaram sem SQL e o EX foi 12/50; com k = 3, nenhuma sem SQL e EX 25/50 (o B0 fez 28/50): diferença +0,26, limite inferior +0,14, e k = 3. A mudança fortalece o B1, o braço sem treino, e torna mais difíceis, não mais fáceis, os vereditos de custo e de qualidade do SLM contra ele.
- **O Apêndice B sem chamadas de reparo suficientes** (seção 5 e D17). O reparo só acontece quando o SQL falha ou volta vazio, e o professor quase não falha nesta carga: 6 chamadas de reparo no K1, que viram as 6 linhas de reparo do treino, e 5 na execução do B0 na calibração, contra `min_calls` = 100. Na mesma taxa, o teste daria entre 4 e 12. Com menos de `min_calls` chamadas de reparo, o veredito do Apêndice B é "inconclusivo" por desenho, reportado com o n e o poder. O piso é o mesmo que a seção 5 já usa no A5 e a 6.4 na seleção, e a regra é fixada antes de qualquer chamada de reparo no teste. Declarada em `prereg/DEVIATIONS.md`, com o código que a aplica.
- **A amostra do S2 nos call sites do agente** (S2 e D21). A deduplicação exata reduzia esses call sites a quase nada (3.336 chamadas viravam 5 linhas num deles, e o cluster que os reúne ficou com 415) e apagava a frequência com que o professor dá cada resposta: o SLM veria um passo raro com o mesmo peso do caminho comum. A amostra por frequência preserva a distribuição das decisões do professor, como o S2 já pede para o corte por (pergunta, call site), e cada cluster fica com o mesmo número de linhas que tinha. Declarada em `prereg/DEVIATIONS.md`, com o código que a aplica.

**Mudanças já registradas em `prereg/DEVIATIONS.md`, que não mudam o texto desta spec:**
- **Provedor de treino e de serving, e a GPU de referência** (09/11/2026). Os adaptadores treinam num serviço de fine-tuning gerenciado, em vez do provedor de GPU registrado, e o serving roda em outro provedor, com o mesmo servidor de inferência e os mesmos pesos. A GPU de referência passou de uma L40S a uma A100 80GB, antes da leitura zero-shot do piloto, porque a L40S não estava disponível no novo provedor nos data centers com volume de rede. Motivo: disponibilidade. A acurácia dos braços com SLM depende desses adaptadores, e o custo do SLM e o p95 dele são medidos na A100; o preço do provedor registrado para a mesma GPU é reportado como sensibilidade.
- **Patch 16 no agente** (10/11/2026). O parser da escolha de ferramenta do CHESS passa a aceitar o nome da ferramenta em JSON, seguido de argumentos ou fechado pela tag de raciocínio; o prompt e todas as outras regras não mudam, em todos os braços. Motivo: o parser original só aceitava `<tool_call>nome</tool_call>`, e os modelos abertos respondiam a ferramenta certa em outro formato, e o agente parava sem SQL; texto livre, tags vazias e ferramentas desconhecidas continuam falhando. O piloto do B0 e o K1 rodaram com o parser estrito: 1 das 2.198 chamadas de escolha de ferramenta do piloto e 3 das 9.167 do K1 passariam com o patch, e nenhuma chamada que o parser estrito aceitou muda de ferramenta.
- **A amostra dos exemplos do B1** (10/11/2026). Os exemplos dos call sites do agente vinham de qualquer passo das invocações do professor, e esses prompts não carregam estado: no primeiro passo, a alternativa barata via os passos seguintes do professor e pulava as etapas antes do SQL. Corrigido: cada passo recebe exemplos do mesmo passo, sorteados com `seeds.few_shot`, e uma falta é completada pelos passos vizinhos. A execução do piloto com k = 3 antes da correção (EX 7/50) foi substituída.
- **O embaralhamento do teste de carga** (10/11/2026). O teste de carga embaralha as chamadas com `seeds.loadtest_shuffle` antes de fatiar os níveis de concorrência, decidido antes de qualquer teste de carga. Motivo: na ordem do arquivo, os seis níveis liam só os primeiros 19% das chamadas da calibração, de 3 ou 4 dos 11 bancos por nível e uma mistura diferente em cada um; embaralhado, cada nível tira de 165 a 176 perguntas de 10 ou 11 bancos. A regra do custo não muda.

**Nota de 10/11/2026 sobre a primeira linha de `prereg/DEVIATIONS.md`.** A linha de 09/11/2026 diz que o serving roda ao preço da L40S no novo provedor ("L40S price"). A linha seguinte, do mesmo dia, trocou a GPU de referência para a A100 80GB antes de qualquer medição de custo: o preço que o custo do SLM usa é o do provedor de serving para a A100, e a sensibilidade é o preço do provedor registrado para a mesma GPU, de 09/11/2026, não o da L40S de 30/09/2026. As duas linhas ficam como foram escritas; esta nota corrige a leitura da primeira.

| Problema depois do Estágio 0 | Onde está a correção na v2.4 |
|---|---|
| A spec mandava o K1 pela assinatura, e ele rodou pela API paga | seção 3, 7.3, D6, D25 e esta seção |
| A regra do k do B1, por chamada sobre réplicas, não via o agente parar antes do SQL | D23 e esta seção |
| O veredito do Apêndice B não tinha piso de chamadas de reparo, e o professor quase não repara | seção 5, D17 e esta seção |
| A deduplicação exata apagava a frequência das decisões do professor nos call sites do agente | S2, D21 e esta seção |
| A primeira linha dos desvios fala do preço da L40S | esta seção (nota de 10/11/2026) |

---

## Glossário dos rótulos do paper

- **WD1, WD2** — definições de SLM e LLM (seção 2.1, p.2)
- **V1–V3** — as três visões (seção 2.2, p.2)
- **A1–A7** — argumentos de sustentação (seção 3, p.3–6)
- **AV1–AV3** — visões alternativas (seção 4, p.6–8)
- **CA1–CA4** — contra-argumentos que sustentam as visões alternativas (seção 4, p.7–8)
- **A8–A13** — réplicas do paper às visões alternativas (seção 4, p.7–8)
- **B1–B3** — barreiras à adoção (seção 5, p.8)
- **S1–S6** — passos do algoritmo de conversão (seção 6, p.9)
- **D1–D26** — decisões deste projeto (seção 10)
