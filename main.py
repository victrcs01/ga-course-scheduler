import pandas as pd
import numpy as np
import re
import random
import networkx as nx
import matplotlib.pyplot as plt 
from datetime import datetime

# ==============================================================================
# CONFIGURAÇÕES DO USUÁRIO
# ==============================================================================
# Esta seção define as regras de negócio e os parâmetros do algoritmo genético.
# A alteração destes valores permite personalizar a simulação para diferentes
# cenários e prioridades do aluno.

# Horários em que o aluno ESTÁ disponível para aulas.
# O formato é um dicionário onde a chave é o dia da semana (0=Domingo, 1=Segunda, ..., 6=Sábado)
# e o valor é uma lista de tuplas, cada uma representando um intervalo de tempo ('HH:MM', 'HH:MM').
DISPONIBILIDADE_USUARIO = {
    0: [], 
    1: [('18:00', '23:00')], 
    2: [('16:00', '23:00')], 
    3: [('18:00', '23:00')], 
    4: [('16:00', '23:00')], 
    5: [('18:00', '23:00')], 
    6: [('07:00', '18:00')] 
}

# Regra de negócio: Define os limites de carga horária (em horas) que o aluno
# pode ou deve cursar em um único semestre.
CH_MINIMA_SEMESTRE = 225  # Mínimo de horas para ser considerado um semestre válido.
CH_MAXIMA_SEMESTRE = 480  # Máximo de horas para evitar sobrecarga do aluno.

# Regra de negócio: Percentual mínimo do total de horas do curso que o aluno precisa
# ter concluído para poder se matricular em TCC e Estágio.
PCT_MIN_TCC = 0.80      # Ex: 80% do curso concluído para liberar a matrícula no TCC.
PCT_MIN_ESTAGIO = 0.60  # Ex: 60% do curso concluído para liberar a matrícula no Estágio.

# Parâmetros do Algoritmo Genético (AG):
# Estes valores controlam o comportamento e a performance do processo de otimização.
TAMANHO_POPULACAO = 300 # Número de "horários possíveis" (indivíduos) em cada geração.
NUM_GERACOES = 150      # Quantidade de ciclos de evolução do AG.
TAXA_MUTACAO = 0.15     # Probabilidade de uma disciplina ser aleatoriamente adicionada ou removida de um horário.

# Pesos da Otimização (Função de Fitness):
# Define a importância de cada critério ao avaliar a "qualidade" de um horário gerado.
# Valores maiores indicam maior prioridade.
PESO_CRITICIDADE = 50   # Prioriza disciplinas que são pré-requisitos para muitas outras.
PESO_ANTIGUIDADE = 500  # Prioriza disciplinas de períodos mais antigos (ex: 1º, 2º semestre).
PESO_FORMATURA = 100000 # Penalidade ou bônus altíssimo para TCC e Estágio, para forçar sua inclusão no final do curso.
PESO_DISPERSAO = 10000  # Penaliza horários que misturam disciplinas de períodos muito distantes (ex: 1º e 8º), buscando coerência.

# Códigos das disciplinas especiais, usados para aplicar regras de negócio específicas.
CODIGOS_TCC = [ 'EEE052'] 
CODIGOS_ESTAGIO = ['EEE054']

# ==============================================================================
# 1. PARSERS E UTILITÁRIOS
# ==============================================================================

def limpar_codigo(texto):
    """Padroniza códigos (Ex: ' MAT 001 ' -> 'MAT001')."""
    if pd.isna(texto): return None
    texto = str(texto).upper().strip()
    
    match = re.search(r'([A-Z]{3})\s*(\d{3})', texto)
    if match:
        return f"{match.group(1)}{match.group(2)}"
        
    if any(s in texto for s in CODIGOS_TCC + CODIGOS_ESTAGIO):
        return texto
        
    return None

def minutes_from_time(time_str):
    try:
        if isinstance(time_str, str):
            h, m = map(int, time_str.split(':'))
            return h * 60 + m
    except:
        pass
    return 0

def parse_horario_oferta(horario_str):
    if pd.isna(horario_str) or str(horario_str).strip() in ['-', 'A COMBINAR']:
        return []

    mapa_dias = {
        'SEG': 1, 'TER': 2, 'QUA': 3, 'QUI': 4, 'SEX': 5, 'SÁB': 6, 'SAB': 6, 'DOM': 0,
        'SEGUNDA': 1, 'TERÇA': 2, 'QUARTA': 3, 'QUINTA': 4, 'SEXTA': 5, 'SÁBADO': 6
    }
    slots = []
    
    linhas = str(horario_str).replace('/', '\n').split('\n')
    
    for linha in linhas:
        linha = linha.strip().upper()
        if not linha: continue
        
        match = re.search(r'(\d{1,2}:\d{2})\s+(\d{1,2}:\d{2})\s+\((.*?)\)', linha)
        if match:
            h_ini, h_fim, dia_raw = match.groups()
            
            dia_cod = -1
            for k, v in mapa_dias.items():
                if k in dia_raw:
                    dia_cod = v
                    break
            
            if dia_cod != -1:
                slots.append({
                    'dia': dia_cod,
                    'inicio': minutes_from_time(h_ini),
                    'fim': minutes_from_time(h_fim),
                    'display': f"{dia_raw} {h_ini}-{h_fim}"
                })
    return slots

def checar_compatibilidade_horario(class_slots, user_slots):
    if not class_slots: return True 
    if not user_slots and class_slots: return False

    for ts in class_slots:
        fits_this_slot = False
        for us in user_slots:
            if ts['dia'] == us['dia']:
                if ts['inicio'] >= us['inicio'] and ts['fim'] <= us['fim']:
                    fits_this_slot = True
                    break
        if not fits_this_slot:
            return False
    return True

# ==============================================================================
# 2. MODELAGEM (Gestor Acadêmico)
# ==============================================================================
# A classe GestorAcademico é o cérebro do sistema. Ela é responsável por:
# 1. Ler e interpretar os dados do aluno (histórico) e da universidade (oferta de disciplinas, regras de pré-requisito).
# 2. Modelar o curso como um grafo, onde as disciplinas são nós e os pré-requisitos são arestas direcionadas.
# 3. Manter o estado atual do aluno: o que já foi cursado, o que está pendente.
# 4. Calcular métricas importantes, como a "criticidade" de uma disciplina.
# 5. Determinar, a cada semestre, quais disciplinas estão realmente disponíveis para o aluno cursar.

class GestorAcademico:
    """
    Modela o ambiente acadêmico, gerenciando o progresso do aluno, as regras do curso
    e a oferta de disciplinas para alimentar o otimizador.
    """
    def __init__(self, arq_historico, arq_oferta, arq_regras):
        print(f"Lendo bases de dados...")
        self.historico = pd.read_excel(arq_historico)
        self.oferta = pd.read_excel(arq_oferta)
        self.regras_df = pd.read_excel(arq_regras)
        
        # Estrutura de dados principal: um grafo direcionado para representar o fluxo do curso.
        self.grafo_curso = nx.DiGraph()

        # Estado do aluno
        self.disciplinas_concluidas = set() # Conjunto de códigos das disciplinas aprovadas/dispensadas.
        self.disciplinas_pendentes = []     # Lista de códigos de disciplinas a serem cursadas.

        # Informações processadas
        self.oferta_processada = {}         # Dicionário de disciplinas disponíveis para matrícula no semestre atual.
        self.pesos_disciplinas = {}         # Dicionário que armazena a "criticidade" de cada disciplina.
        self.nomes_disciplinas = {}         # Mapeamento de código para nome da disciplina.
        self.ch_total_curso = 0             # Carga horária total do curso, para cálculo de progresso.
        self.semestres_disciplinas = {}     # Mapeamento do semestre ideal de cada disciplina.
        
        self._inicializar()

    def _inicializar(self):
        """
        Orquestra o pré-processamento dos dados:
        - Separa as disciplinas concluídas das pendentes.
        - Mapeia informações importantes como nomes e semestres.
        - Constrói a estrutura de pré-requisitos (grafo).
        - Calcula métricas como a carga horária total e a criticidade.
        - Prepara a primeira lista de disciplinas ofertadas e viáveis.
        """
        print("--- Processando Histórico e Regras ---")
        self.historico.columns = self.historico.columns.str.strip()
        self.oferta.columns = self.oferta.columns.str.strip()
        
        # 1. Identifica disciplinas concluídas a partir do histórico.
        mask_concluidas = self.historico['Situação'].astype(str).str.contains(r'Aprovad|Dispensad', case=False, na=False)
        codigos_concluidos = self.historico[mask_concluidas]['Código'].apply(limpar_codigo).dropna().unique()
        self.disciplinas_concluidas = set(codigos_concluidos)
        
        # 2. As disciplinas pendentes são todas as outras que não foram concluídas.
        codigos_pendentes = self.historico[~mask_concluidas]['Código'].apply(limpar_codigo).dropna().unique()
        self.disciplinas_pendentes = [c for c in codigos_pendentes if c not in self.disciplinas_concluidas]
        
        # 3. Extrai o semestre "ideal" de cada disciplina, se disponível. Isso ajuda o AG a priorizar matérias mais antigas.
        if 'Semestre' in self.historico.columns:
            for _, row in self.historico.iterrows():
                c = limpar_codigo(row.get('Código'))
                s = row.get('Semestre')
                if c and pd.notna(s):
                    try:
                        self.semestres_disciplinas[c] = int(s)
                    except:
                        self.semestres_disciplinas[c] = 12 # Joga para o final se não for um número
        
        # 4. Constrói as estruturas de dados centrais.
        self._mapear_nomes()
        self._construir_grafo()
        self._calcular_ch_total_curso()
        self._calcular_criticidade()
        
        # 5. Prepara a primeira "rodada" de disciplinas que o aluno pode cursar.
        self.atualizar_oferta_viavel()

    def _mapear_nomes(self):
        """Cria um dicionário para facilitar a consulta de nomes de disciplinas a partir de seus códigos."""
        for _, row in self.oferta.iterrows():
            c = limpar_codigo(row.get('Código'))
            n = row.get('Título')
            if c and n: self.nomes_disciplinas[c] = str(n).strip()
        for _, row in self.historico.iterrows():
            c = limpar_codigo(row.get('Código'))
            n = row.get('Atividade acadêmica')
            if c and c not in self.nomes_disciplinas:
                self.nomes_disciplinas[c] = str(n).strip()

    def _construir_grafo(self):
        """
        Modela a estrutura de pré-requisitos do curso.
        - Cada disciplina é um "nó" no grafo.
        - Uma aresta do nó A para o nó B significa que "A é pré-requisito de B".
        - Essa estrutura permite calcular dependências e a criticidade de forma eficiente.
        """
        # Adiciona todas as disciplinas do histórico como nós no grafo.
        for _, row in self.historico.iterrows():
            disc = limpar_codigo(row.get('Código'))
            if disc and not self.grafo_curso.has_node(disc):
                ch = 60
                if str(row.get('CH')).isdigit(): ch = int(row.get('CH'))
                self.grafo_curso.add_node(disc, ch=ch)

        # Lê a planilha de regras para adicionar as arestas (pré-requisitos).
        for _, row in self.regras_df.iterrows():
            disc = limpar_codigo(row.get('Atividade Acadêmica'))
            if not disc: continue
            
            ch = 60
            if str(row.get('Carga Horária')).isdigit(): ch = int(row.get('Carga Horária'))
            
            if not self.grafo_curso.has_node(disc):
                self.grafo_curso.add_node(disc, ch=ch)
            else:
                 self.grafo_curso.nodes[disc]['ch'] = ch
            
            # Extrai os códigos da coluna de pré-requisitos.
            prereqs_raw = str(row.get('Pré-requisitos', ''))
            if 'Não há' not in prereqs_raw and prereqs_raw.strip() != '-':
                codigos_req = re.findall(r'([A-Z]{3,5}\d{0,3})', str(prereqs_raw).upper().replace(" ", ""))
                for match_req in codigos_req:
                    req_limpo = limpar_codigo(match_req)
                    if req_limpo:
                        # Adiciona a aresta: pré-requisito -> disciplina
                        self.grafo_curso.add_edge(req_limpo, disc)
        
        # Garante que TCC e Estágio existam no grafo.
        for c in CODIGOS_TCC:
             if c not in self.grafo_curso: self.grafo_curso.add_node(c, ch=60)
        for c in CODIGOS_ESTAGIO:
             if c not in self.grafo_curso: self.grafo_curso.add_node(c, ch=160)

    def _calcular_ch_total_curso(self):
        """
        Calcula a carga horária total do curso, somando a CH de todas as disciplinas
        no histórico do aluno. Essencial para calcular o percentual de progresso.
        """
        print("DEBUG: Calculando CH Total...")
        self.ch_total_curso = 0
        coluna_encontrada = None
        possiveis_colunas = ['Carga Horária', 'CH', 'C.H.', 'Carga horária', 'ch']
        
        for col in possiveis_colunas:
            if col in self.historico.columns:
                coluna_encontrada = col
                break
        
        if coluna_encontrada:
            soma_ch = pd.to_numeric(self.historico[coluna_encontrada], errors='coerce').fillna(0).sum()
            self.ch_total_curso = int(soma_ch)
        else:
            # Fallback: se não encontrar a coluna, soma a CH dos nós do grafo.
            for node in self.grafo_curso.nodes(data=True):
                self.ch_total_curso += node[1].get('ch', 60)

    def _calcular_criticidade(self):
        """
        Calcula a "criticidade" de cada disciplina.
        Regra de negócio: uma disciplina é considerada "crítica" se ela for um pré-requisito
        para muitas outras disciplinas futuras.
        - A criticidade é medida pelo número de "descendentes" que um nó (disciplina) possui no grafo.
        - O AG usará esse peso para priorizar matérias que "destravam" o restante do curso.
        """
        for node in self.grafo_curso.nodes():
            try:
                # Descendentes = todas as disciplinas que dependem desta, direta ou indiretamente.
                descendants = nx.descendants(self.grafo_curso, node)
                self.pesos_disciplinas[node] = len(descendants) * 10
            except:
                self.pesos_disciplinas[node] = 10 # Valor padrão caso haja algum erro

    def exportar_grafo_imagem(self, nome_arquivo='fluxograma_curso.png'):
        print(f"Gerando imagem do grafo: {nome_arquivo}...")
        plt.figure(figsize=(16, 12))
        node_colors = []
        node_sizes = []
        labels = {}
        max_crit = max(self.pesos_disciplinas.values()) if self.pesos_disciplinas else 1
        
        for node in self.grafo_curso.nodes():
            labels[node] = node
            if node in self.disciplinas_concluidas:
                node_colors.append('#90EE90')
            elif any(t in node for t in CODIGOS_TCC + CODIGOS_ESTAGIO):
                node_colors.append('#FFD700')
            else:
                crit = self.pesos_disciplinas.get(node, 10)
                if crit > max_crit * 0.5:
                    node_colors.append('#FF6B6B')
                else:
                    node_colors.append('#87CEFA')
            
            crit = self.pesos_disciplinas.get(node, 10)
            node_sizes.append(500 + (crit/max_crit)*1500)

        try:
            pos = nx.kamada_kawai_layout(self.grafo_curso)
        except:
            pos = nx.spring_layout(self.grafo_curso, seed=42)
        
        nx.draw_networkx_nodes(self.grafo_curso, pos, node_color=node_colors, node_size=node_sizes, alpha=0.9)
        nx.draw_networkx_labels(self.grafo_curso, pos, labels, font_size=8, font_weight='bold')
        nx.draw_networkx_edges(self.grafo_curso, pos, edge_color='gray', arrows=True, alpha=0.4, arrowsize=15)
        
        plt.axis('off')
        plt.savefig(nome_arquivo, dpi=300, bbox_inches='tight')
        plt.close()

    def atualizar_oferta_viavel(self):
        pool = {}
        oferta_codigos = self.oferta['Código'].apply(limpar_codigo)
        
        ch_concluida = sum(self.grafo_curso.nodes[c].get('ch', 60) for c in self.disciplinas_concluidas if c in self.grafo_curso)
        percentual_concluido = (ch_concluida / self.ch_total_curso) if self.ch_total_curso > 0 else 0
        
        print(f"   > Progresso: {percentual_concluido*100:.1f}% ({ch_concluida}/{self.ch_total_curso})")

        disciplinas_para_excel = self.disciplinas_pendentes[:]
        
        modo_forcar_tcc = False
        comuns_disponiveis = 0
        for dp in disciplinas_para_excel:
            if dp not in CODIGOS_TCC and dp not in CODIGOS_ESTAGIO:
                pre_reqs = list(self.grafo_curso.predecessors(dp)) if dp in self.grafo_curso else []
                if all(pr in self.disciplinas_concluidas for pr in pre_reqs):
                     if dp in oferta_codigos.values: comuns_disponiveis += 1

        if comuns_disponiveis == 0 and percentual_concluido > 0.70:
            modo_forcar_tcc = True

        cod_tcc_pendente = next((c for c in CODIGOS_TCC if c in self.disciplinas_pendentes), None)
        if cod_tcc_pendente:
            if percentual_concluido >= PCT_MIN_TCC or modo_forcar_tcc:
                pool[cod_tcc_pendente] = [{
                    'id': 'TCC', 'slots': [], 'ch': self.grafo_curso.nodes[cod_tcc_pendente].get('ch', 60), 
                    'prof': 'Orientador'
                }]
                if cod_tcc_pendente in disciplinas_para_excel: disciplinas_para_excel.remove(cod_tcc_pendente)
            else:
                if cod_tcc_pendente in disciplinas_para_excel: disciplinas_para_excel.remove(cod_tcc_pendente)

        cod_est_pendente = next((c for c in CODIGOS_ESTAGIO if c in self.disciplinas_pendentes), None)
        if cod_est_pendente:
            if percentual_concluido >= PCT_MIN_ESTAGIO:
                pool[cod_est_pendente] = [{
                    'id': 'EST', 'slots': [], 'ch': self.grafo_curso.nodes[cod_est_pendente].get('ch', 160), 
                    'prof': 'Supervisor'
                }]
                if cod_est_pendente in disciplinas_para_excel: disciplinas_para_excel.remove(cod_est_pendente)
            else:
                if cod_est_pendente in disciplinas_para_excel: disciplinas_para_excel.remove(cod_est_pendente)

        for codigo_pendente in disciplinas_para_excel:
            pre_reqs = list(self.grafo_curso.predecessors(codigo_pendente)) if codigo_pendente in self.grafo_curso else []
            if all(pr in self.disciplinas_concluidas for pr in pre_reqs):
                
                mask_oferta = (oferta_codigos == codigo_pendente)
                df_turmas = self.oferta[mask_oferta]
                
                turmas = []
                for _, row in df_turmas.iterrows():
                    slots = parse_horario_oferta(row['Horário'])
                    ch = 60
                    if str(row.get('CH')).isdigit(): ch = int(row.get('CH'))
                    
                    turmas.append({
                        'id': row.get('Id.', 'U'),
                        'slots': slots,
                        'ch': ch,
                        'prof': str(row.get('Professores\n(nome, nº de inscrição, encargo)', 'N/A')).split(',')[0]
                    })
                
                if turmas:
                    pool[codigo_pendente] = turmas

        self.oferta_processada = pool
        return len(pool)

    def registrar_conclusao(self, codigos_cursados):
        for c in codigos_cursados:
            if c in self.disciplinas_pendentes:
                self.disciplinas_pendentes.remove(c)
                self.disciplinas_concluidas.add(c)
        return self.atualizar_oferta_viavel()

    def diagnosticar_bloqueio_real(self, codigo, user_slots_parsed):
        ch_concluida = sum(self.grafo_curso.nodes[c].get('ch', 0) for c in self.disciplinas_concluidas if c in self.grafo_curso)
        percentual_concluido = (ch_concluida / self.ch_total_curso) * 100 if self.ch_total_curso > 0 else 0

        if codigo in CODIGOS_TCC and percentual_concluido < (PCT_MIN_TCC * 100):
            return f"Travado: Requer {PCT_MIN_TCC*100}% do curso (Atual: {percentual_concluido:.1f}%)"
        
        if codigo in CODIGOS_ESTAGIO and percentual_concluido < (PCT_MIN_ESTAGIO * 100):
            return f"Travado: Requer {PCT_MIN_ESTAGIO*100}% do curso (Atual: {percentual_concluido:.1f}%)"

        pre_reqs = list(self.grafo_curso.predecessors(codigo)) if codigo in self.grafo_curso else []
        faltantes = [p for p in pre_reqs if p not in self.disciplinas_concluidas]
        
        if faltantes:
            nomes = [f"{f}" for f in faltantes]
            return f"Travado por Pré-requisito: {', '.join(nomes)}"

        if codigo not in self.oferta_processada:
            return "Não ofertada neste semestre"

        turmas = self.oferta_processada[codigo]
        alguma_cabe = False
        for t in turmas:
            if checar_compatibilidade_horario(t['slots'], user_slots_parsed):
                alguma_cabe = True
                break
        
        if not alguma_cabe:
            return "Nenhuma turma ofertada cabe no seu horário"
        
        return "Disponível (Não selecionada por priorização)"

# ==============================================================================
# 3. ALGORITMO GENÉTICO
# ==============================================================================
# Esta classe implementa o Algoritmo Genético (AG) para encontrar a grade horária ótima.
# O AG é uma técnica de otimização inspirada na evolução biológica.
#
# Conceitos-chave:
# - Gene: Representa uma única disciplina ofertada. O valor do gene pode ser -1 (não cursar)
#   ou um índice (indicando qual turma daquela disciplina cursar).
# - Indivíduo (ou Cromossomo): É uma lista de genes. Representa uma grade horária completa
#   e candidata para o semestre. Ex: [-1, 0, -1, 1, 0] pode significar:
#   "Não cursar a disciplina A, cursar a turma 0 de B, não cursar C, cursar a turma 1 de D...".
# - População: Uma coleção de indivíduos. A cada geração, a população evolui.
# - Fitness: Uma função que atribui uma pontuação a cada indivíduo, indicando quão "boa"
#   aquela grade horária é. O AG tenta maximizar essa pontuação.
# - Evolução: O processo de criar novas gerações através de:
#   - Seleção: Indivíduos com maior fitness têm mais chance de "reproduzir".
#   - Crossover (Cruzamento): Combina partes de dois indivíduos "pais" para criar um "filho".
#   - Mutação: Introduz pequenas alterações aleatórias nos filhos para garantir diversidade.

class OtimizadorGenetico:
    def __init__(self, gestor, disponibilidade_usuario, ignorar_conflito=False):
        self.gestor = gestor
        # O "genoma" é a lista de todas as disciplinas que o aluno PODE cursar neste semestre.
        self.genes = list(gestor.oferta_processada.keys())
        self.user_slots = self._parse_user_availability(disponibilidade_usuario)
        # Modo "Teimoso": se True, ignora os conflitos com a agenda do usuário, mas os penaliza.
        # Útil para encontrar uma grade "possível" quando nenhuma se encaixa perfeitamente.
        self.ignorar_conflito = ignorar_conflito
        
    def _parse_user_availability(self, disp):
        """Converte o dicionário de disponibilidade do usuário para o formato interno em minutos."""
        slots = []
        for dia, intervalos in disp.items():
            for ini, fim in intervalos:
                slots.append({
                    'dia': dia, 
                    'inicio': minutes_from_time(ini), 
                    'fim': minutes_from_time(fim)
                })
        return slots

    def criar_individuo(self):
        """
        Cria um indivíduo aleatório (uma grade horária candidata).
        Para cada disciplina (gene), decide aleatoriamente se o aluno irá cursá-la.
        A chance de inclusão é maior para disciplinas de semestres mais antigos e para TCC/Estágio.
        """
        ind = []
        for cod in self.genes:
            opcoes = self.gestor.oferta_processada[cod]
            
            # Filtra turmas que se encaixam no horário do usuário.
            indices_validos = []
            if not self.ignorar_conflito:
                for idx, turma in enumerate(opcoes):
                    if checar_compatibilidade_horario(turma['slots'], self.user_slots):
                        indices_validos.append(idx)
            else:
                indices_validos = list(range(len(opcoes))) # No modo teimoso, todas as turmas são válidas.
            
            # Aumenta a probabilidade de selecionar disciplinas especiais (TCC/Estágio)
            # e disciplinas de períodos mais antigos.
            peso_extra = 0
            if cod in CODIGOS_TCC or cod in CODIGOS_ESTAGIO: 
                peso_extra = 0.9 
            
            semestre = self.gestor.semestres_disciplinas.get(cod, 10)
            peso_semestre = max(0, (10 - semestre)) * 10 
            
            chance_inclusao = 0.4 + (peso_semestre / 100.0) + peso_extra
            
            # Com base na chance calculada, decide se inclui a disciplina.
            if random.random() < chance_inclusao:
                if indices_validos:
                    # Se for incluir, escolhe uma das turmas válidas aleatoriamente.
                    ind.append(random.choice(indices_validos))
                else:
                    # Se não há turmas válidas, marca como não cursada.
                    ind.append(-1)
            else:
                ind.append(-1)
        return ind

    def fitness(self, ind):
        """
        Calcula a pontuação (fitness) de um indivíduo (grade horária).
        O objetivo é maximizar essa pontuação. A pontuação é uma soma de bônus e penalidades.

        Penalidades (valores negativos grandes):
        - PENALIDADE_HORARIO: Conflito com a agenda do usuário.
        - PENALIDADE_CONFLITO: Conflito de horário entre duas disciplinas na mesma grade.
        - PESO_DISPERSAO: Cursar matérias de períodos muito distantes (ex: 1º e 8º).
        - Violação de CH mínima ou máxima.

        Bônus (valores positivos):
        - PESO_CRITICIDADE: Disciplinas que liberam muitas outras.
        - PESO_ANTIGUIDADE: Disciplinas de períodos mais antigos.
        - PESO_FORMATURA: TCC e Estágio.
        - Carga horária total (um pequeno bônus por hora).
        """
        score = 0
        ch_total = 0
        slots_ocupados = [] 
        disciplinas_count = 0
        periodos_selecionados = []
        
        PENALIDADE_CONFLITO = 100000 # Penalidade por choque de horário entre disciplinas.
        PENALIDADE_HORARIO = 100000  # Penalidade por choque com o horário do usuário.
        
        if self.ignorar_conflito:
            PENALIDADE_HORARIO = 100 # Penalidade menor no modo "teimoso".
            
        for i, gene in enumerate(ind):
            if gene == -1: continue # Ignora disciplinas não selecionadas.
            
            cod = self.genes[i]
            turma = self.gestor.oferta_processada[cod][gene]
            
            semestre_disc = self.gestor.semestres_disciplinas.get(cod, 10)
            periodos_selecionados.append(semestre_disc)
            
            # 1. Penalidade por conflito com a agenda do usuário.
            if not self.ignorar_conflito:
                if not checar_compatibilidade_horario(turma['slots'], self.user_slots):
                    score -= PENALIDADE_HORARIO
            
            # 2. Penalidade por conflito interno (duas aulas no mesmo horário).
            conflito_interno = False
            if turma['slots']: 
                for ts in turma['slots']:
                    for os in slots_ocupados:
                        if ts['dia'] == os['dia']: # Se no mesmo dia...
                            # ... checa se há sobreposição de tempo.
                            if max(ts['inicio'], os['inicio']) < min(ts['fim'], os['fim']):
                                conflito_interno = True
                                break
                    if conflito_interno: break
                    slots_ocupados.append(ts) # Adiciona à lista de horários já ocupados.
            
            if conflito_interno:
                score -= PENALIDADE_CONFLITO
                
            # 3. Bonificações baseadas nas prioridades definidas.
            peso_critico = self.gestor.pesos_disciplinas.get(cod, 10)
            semestre = self.gestor.semestres_disciplinas.get(cod, 10)
            
            # Bônus maior para disciplinas mais antigas.
            bonus_semestre = max(0, (12 - semestre)) * PESO_ANTIGUIDADE
            
            # Bônus gigante para TCC e Estágio.
            bonus_formatura = 0
            if cod in CODIGOS_TCC or cod in CODIGOS_ESTAGIO:
                bonus_formatura = PESO_FORMATURA

            score += (turma['ch'] * 5) + (peso_critico * PESO_CRITICIDADE) + bonus_semestre + bonus_formatura
            
            ch_total += turma['ch']
            disciplinas_count += 1
            
        # Penalidade por dispersão de períodos.
        if periodos_selecionados:
            min_p = min(periodos_selecionados)
            max_p = max(periodos_selecionados)
            diff = max_p - min_p
            
            # Se a diferença entre o menor e o maior período for muito grande, penaliza.
            if diff > 4:
                score -= (diff - 4) * PESO_DISPERSAO

        # Penalidades por carga horária fora dos limites definidos.
        if disciplinas_count > 0:
            if ch_total < CH_MINIMA_SEMESTRE: 
                score -= 200 
            if ch_total > CH_MAXIMA_SEMESTRE:
                score -= (ch_total - CH_MAXIMA_SEMESTRE) * 1000
            
        return score

    def executar(self):
        """
        Roda o processo evolutivo do Algoritmo Genético.
        """
        if not self.genes: return [], 0 # Se não há disciplinas ofertadas, não há o que fazer.
        
        # 1. Cria a população inicial com indivíduos aleatórios.
        pop = [self.criar_individuo() for _ in range(TAMANHO_POPULACAO)]
        melhor_ind = None
        melhor_fit = -float('inf')
        
        # 2. Loop de gerações.
        for _ in range(NUM_GERACOES):
            # Calcula o fitness de cada indivíduo na população.
            fits = [(ind, self.fitness(ind)) for ind in pop]
            # Ordena a população pelo fitness, do melhor para o pior.
            fits.sort(key=lambda x: x[1], reverse=True)
            
            # Guarda o melhor indivíduo encontrado até agora.
            if fits[0][1] > melhor_fit:
                melhor_fit = fits[0][1]
                melhor_ind = fits[0][0][:]
                
            # 3. Cria a nova geração.
            # Elitismo: o melhor indivíduo da geração atual passa direto para a próxima.
            nova_pop = [fits[0][0]]
            
            while len(nova_pop) < TAMANHO_POPULACAO:
                # Seleção: escolhe dois pais aleatoriamente do grupo dos 50 melhores.
                parent1 = random.choice(fits[:50])[0]
                parent2 = random.choice(fits[:50])[0]
                
                # Crossover: cria um filho combinando partes dos dois pais.
                cut = random.randint(0, len(parent1)-1)
                child = parent1[:cut] + parent2[cut:]
                
                # Mutação: com uma pequena chance, altera um gene aleatório do filho.
                if random.random() < TAXA_MUTACAO:
                    idx = random.randint(0, len(child)-1) # Escolhe um gene (disciplina) para mutar.
                    opcoes = self.gestor.oferta_processada[self.genes[idx]]
                    
                    # Se a disciplina não estava sendo cursada, tenta adicioná-la.
                    if child[idx] == -1:
                        indices_validos = [k for k, t in enumerate(opcoes) if checar_compatibilidade_horario(t['slots'], self.user_slots)]
                        if indices_validos:
                            child[idx] = random.choice(indices_validos)
                        else: # Se não couber no horário, escolhe qualquer uma (a fitness vai penalizar)
                            child[idx] = random.randint(0, len(opcoes)-1)
                    else:
                        # Se já estava sendo cursada, remove (muta para -1).
                        child[idx] = -1 
                
                nova_pop.append(child)
            pop = nova_pop # A nova população substitui a antiga.
            
        return melhor_ind, melhor_fit

    def decodificar(self, ind):
        """
        Converte a representação interna do indivíduo (lista de índices) em uma
        grade horária legível para humanos, com nomes de disciplinas, horários, etc.
        """
        if not ind: return [], 0
        plano = []
        ch = 0
        for i, gene in enumerate(ind):
            if gene != -1:
                cod = self.genes[i]
                turma = self.gestor.oferta_processada[cod][gene]
                
                obs = "OK"
                # Se houver conflito com o horário do usuário, marca para revisão.
                if not checar_compatibilidade_horario(turma['slots'], self.user_slots):
                     obs = "CONFLITO HORÁRIO"
                
                semestre = self.gestor.semestres_disciplinas.get(cod, '-')

                horarios_str = "SEM HORÁRIO FIXO"
                if turma['slots']:
                    horarios_str = " | ".join([s['display'] for s in turma['slots']])

                plano.append({
                    'Código': cod,
                    'Nome': self.gestor.nomes_disciplinas.get(cod, cod),
                    'Período': semestre,
                    'Turma': turma['id'],
                    'Horários': horarios_str,
                    'CH': turma['ch'],
                    'Professor': turma['prof'],
                    'Observação': obs
                })
                ch += turma['ch']
        return plano, ch

# ==============================================================================
# 4. EXECUTOR PRINCIPAL
# ==============================================================================
# A função `main` orquestra todo o processo de simulação.
# O fluxo principal é um loop que simula o avanço do aluno semestre por semestre:
#
# 1. Inicializa o `GestorAcademico`, que carrega todos os dados e modela o curso.
# 2. Entra no loop `while True`, onde cada iteração representa um semestre.
# 3. Em cada semestre:
#    a. Verifica se o aluno já se formou ou se está "travado" (sem disciplinas disponíveis).
#    b. Instancia o `OtimizadorGenetico` com as disciplinas que o `GestorAcademico`
#       identificou como viáveis para aquele semestre.
#    c. Executa o algoritmo genético para encontrar a melhor grade horária.
#    d. Se o AG não encontrar nenhuma solução que respeite os horários do aluno,
#       ele tenta novamente no "Modo Teimoso", que ignora conflitos de agenda para
#       priorizar a conclusão de matérias.
#    e. "Matricula" o aluno nas disciplinas da grade encontrada, atualizando o
#       estado no `GestorAcademico`.
# 4. O loop continua até que o aluno se forme ou não haja mais como progredir.
# 5. Ao final, gera um relatório em Excel (`plano_estudos_final.xlsx`) com o plano
#    de estudos completo e detalha quais disciplinas não puderam ser alocadas e o motivo.

def main():
    # 1. Carrega os dados e inicializa o gestor que vai controlar o estado da simulação.
    gestor = GestorAcademico(
        'planilhamento_extrato_integralizacao.xlsx',
        'mapa_oferta.xlsx',
        'percurso_curriculares.xlsx'
    )
    
    # Gera uma imagem do fluxograma do curso para visualização.
    gestor.exportar_grafo_imagem()
    
    # Lista que armazenará o plano de estudos completo, semestre a semestre.
    plano_geral = []
    semestre = 1
    
    # Converte a disponibilidade do usuário para o formato usado nas checagens de diagnóstico.
    user_slots_diag = []
    for dia, intervalos in DISPONIBILIDADE_USUARIO.items():
        for ini, fim in intervalos:
            user_slots_diag.append({
                'dia': dia, 
                'inicio': minutes_from_time(ini), 
                'fim': minutes_from_time(fim)
            })

    print("\n" + "="*80)
    print("INICIANDO SIMULAÇÃO OTIMIZADA".center(80))
    print("="*80)
    
    # 2. Loop principal da simulação (cada iteração = 1 semestre).
    while True:
        n_pend = len(gestor.disciplinas_pendentes)
        n_disp = len(gestor.oferta_processada)

        ch_concluida = sum(gestor.grafo_curso.nodes[c].get('ch', 60) for c in gestor.disciplinas_concluidas if c in gestor.grafo_curso)
        ch_a_cursar = gestor.ch_total_curso - ch_concluida
        print(f"\n>>> SEMESTRE {semestre} (Concluído: {ch_concluida}h | Restante: {ch_a_cursar}h)")

        # Condições de parada do loop.
        if n_pend == 0:
            print(">>> PARABÉNS! Todas as disciplinas foram cursadas.")
            break
        if n_disp == 0:
            print(">>> ALERTA: Nenhuma disciplina disponível (Travas de Pré-requisitos ou Falta de Oferta).")
            break
            
        # 3. Otimização do semestre.
        otimizador = OtimizadorGenetico(gestor, DISPONIBILIDADE_USUARIO)
        melhor_ind, fit = otimizador.executar()
        plano, ch = otimizador.decodificar(melhor_ind)
        
        # Se nenhuma grade foi encontrada, tenta o "Modo Teimoso".
        if not plano:
            print("    ! Aviso: Nenhuma disciplina coube nos horários livres.")
            print("    ! Tentando Modo Teimoso (Ignorando conflitos de agenda)...")
            otimizador_forcado = OtimizadorGenetico(gestor, DISPONIBILIDADE_USUARIO, ignorar_conflito=True)
            melhor_ind, fit = otimizador_forcado.executar()
            plano, ch = otimizador_forcado.decodificar(melhor_ind)
        
        # Se mesmo no modo teimoso não houver solução, encerra.
        if not plano:
            print(">>> ERRO CRÍTICO: Não foi possível alocar nada.")
            break
            
        # Apresenta a grade horária encontrada para o semestre.
        print("-" * 90)
        print(f"{'CÓDIGO':<8} {'PER.':<5} {'TURMA':<5} {'NOME':<35} {'HORÁRIO'}")
        print("-" * 90)
        cursadas_neste_ciclo = []
        for p in sorted(plano, key=lambda x: str(x['Horários'])):
            print(f"{p['Código']:<8} {p['Período']:<5} {p['Turma']:<5} {p['Nome'][:35]:<35} {p['Horários']}")
            
            # Adiciona a disciplina cursada ao plano de estudos geral.
            row = p.copy()
            row['Semestre Sugerido'] = semestre
            plano_geral.append(row)
            cursadas_neste_ciclo.append(p['Código'])
            
        print(f"    Total: {ch} horas")
        
        # 4. Atualiza o estado do aluno, registrando as disciplinas como concluídas.
        gestor.registrar_conclusao(cursadas_neste_ciclo)
        
        semestre += 1
        if semestre > 20: # Trava de segurança para evitar loops infinitos.
            print(">>> Limite de semestres atingido.")
            break

    # 5. Relatório final: se sobraram disciplinas pendentes, diagnostica o motivo.
    if gestor.disciplinas_pendentes:
        print("\n" + "!"*80)
        print("DISCIPLINAS NÃO ALOCADAS AO FINAL".center(80))
        for d in gestor.disciplinas_pendentes:
            motivo = gestor.diagnosticar_bloqueio_real(d, user_slots_diag)
            nome = gestor.nomes_disciplinas.get(d, d)
            per = gestor.semestres_disciplinas.get(d, '-')
            print(f"- {d:<8} (Per:{per}) {nome[:30]:<30} -> {motivo}")
            plano_geral.append({
                'Semestre Sugerido': 'NÃO ALOCADO',
                'Código': d,
                'Nome': nome,
                'Período': per,
                'Observação': motivo,
                'Turma': '-', 'Horários': '-', 'CH': '-', 'Professor': '-'
            })

    # Exporta o resultado final para um arquivo Excel.
    if plano_geral:
        df = pd.DataFrame(plano_geral)
        cols = ['Semestre Sugerido', 'Código', 'Período', 'Nome', 'Turma', 'Horários', 'CH', 'Observação', 'Professor']
        cols = [c for c in cols if c in df.columns]
        df[cols].to_excel('plano_estudos_final.xlsx', index=False)
        print(f"\nArquivo gerado: plano_estudos_final.xlsx")

if __name__ == "__main__":
    main()