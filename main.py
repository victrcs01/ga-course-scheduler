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

# Defina seus horários (0=Dom, 1=Seg, ... 6=Sab)
DISPONIBILIDADE_USUARIO = {
    0: [], 
    1: [('18:00', '23:00')], 
    2: [('16:00', '23:00')], 
    3: [('18:00', '23:00')], 
    4: [('16:00', '23:00')], 
    5: [('18:00', '23:00')], 
    6: [('07:00', '18:00')] 
}

# Parâmetros de Carga Horária por Semestre
CH_MINIMA_SEMESTRE = 225 
CH_MAXIMA_SEMESTRE = 480 

# Limiares de Progresso para Liberar Matérias Especiais
PCT_MIN_TCC = 0.80      # 80% do curso
PCT_MIN_ESTAGIO = 0.60  # 60% do curso

# Configurações do Algoritmo
TAMANHO_POPULACAO = 300
NUM_GERACOES = 150
TAXA_MUTACAO = 0.15

# Pesos da Otimização
PESO_CRITICIDADE = 50   
PESO_ANTIGUIDADE = 500  
PESO_FORMATURA = 100000 
PESO_DISPERSAO = 10000   

# LISTAS DE CÓDIGOS ESPECIAIS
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

class GestorAcademico:
    def __init__(self, arq_historico, arq_oferta, arq_regras):
        print(f"Lendo bases de dados...")
        self.historico = pd.read_excel(arq_historico)
        self.oferta = pd.read_excel(arq_oferta)
        self.regras_df = pd.read_excel(arq_regras)
        
        self.grafo_curso = nx.DiGraph()
        self.disciplinas_concluidas = set()
        self.disciplinas_pendentes = [] 
        self.oferta_processada = {} 
        self.pesos_disciplinas = {}
        self.nomes_disciplinas = {} 
        self.ch_total_curso = 0
        self.semestres_disciplinas = {} 
        
        self._inicializar()

    def _inicializar(self):
        print("--- Processando Histórico e Regras ---")
        self.historico.columns = self.historico.columns.str.strip()
        self.oferta.columns = self.oferta.columns.str.strip()
        
        # 1. Concluídas
        mask_concluidas = self.historico['Situação'].astype(str).str.contains(r'Aprovad|Dispensad', case=False, na=False)
        codigos_concluidos = self.historico[mask_concluidas]['Código'].apply(limpar_codigo).dropna().unique()
        self.disciplinas_concluidas = set(codigos_concluidos)
        
        # 2. Pendentes
        codigos_pendentes = self.historico[~mask_concluidas]['Código'].apply(limpar_codigo).dropna().unique()
        self.disciplinas_pendentes = [c for c in codigos_pendentes if c not in self.disciplinas_concluidas]
        
        # 3. Extrair Semestres Ideais
        if 'Semestre' in self.historico.columns:
            for _, row in self.historico.iterrows():
                c = limpar_codigo(row.get('Código'))
                s = row.get('Semestre')
                if c and pd.notna(s):
                    try:
                        self.semestres_disciplinas[c] = int(s)
                    except:
                        self.semestres_disciplinas[c] = 12 
        
        # 4. Mapeamentos e Grafos
        self._mapear_nomes()
        self._construir_grafo()
        self._calcular_ch_total_curso()
        self._calcular_criticidade()
        
        # 5. Oferta Inicial
        self.atualizar_oferta_viavel()

    def _mapear_nomes(self):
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
        # Adiciona nós do histórico
        for _, row in self.historico.iterrows():
            disc = limpar_codigo(row.get('Código'))
            if disc and not self.grafo_curso.has_node(disc):
                ch = 60
                if str(row.get('CH')).isdigit(): ch = int(row.get('CH'))
                self.grafo_curso.add_node(disc, ch=ch)

        # Processa regras
        for _, row in self.regras_df.iterrows():
            disc = limpar_codigo(row.get('Atividade Acadêmica'))
            if not disc: continue
            
            ch = 60
            if str(row.get('Carga Horária')).isdigit(): ch = int(row.get('Carga Horária'))
            
            if not self.grafo_curso.has_node(disc):
                self.grafo_curso.add_node(disc, ch=ch)
            else:
                 self.grafo_curso.nodes[disc]['ch'] = ch
            
            prereqs_raw = str(row.get('Pré-requisitos', ''))
            if 'Não há' not in prereqs_raw and prereqs_raw.strip() != '-':
                codigos_req = re.findall(r'([A-Z]{3,5}\d{0,3})', str(prereqs_raw).upper().replace(" ", ""))
                for match_req in codigos_req:
                    req_limpo = limpar_codigo(match_req)
                    if req_limpo:
                        self.grafo_curso.add_edge(req_limpo, disc)
        
        for c in CODIGOS_TCC:
             if c not in self.grafo_curso: self.grafo_curso.add_node(c, ch=60)
        for c in CODIGOS_ESTAGIO:
             if c not in self.grafo_curso: self.grafo_curso.add_node(c, ch=160)

    def _calcular_ch_total_curso(self):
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
            for node in self.grafo_curso.nodes(data=True):
                self.ch_total_curso += node[1].get('ch', 60)

    def _calcular_criticidade(self):
        for node in self.grafo_curso.nodes():
            try:
                descendants = nx.descendants(self.grafo_curso, node)
                self.pesos_disciplinas[node] = len(descendants) * 10
            except:
                self.pesos_disciplinas[node] = 10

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

class OtimizadorGenetico:
    def __init__(self, gestor, disponibilidade_usuario, ignorar_conflito=False):
        self.gestor = gestor
        self.genes = list(gestor.oferta_processada.keys())
        self.user_slots = self._parse_user_availability(disponibilidade_usuario)
        self.ignorar_conflito = ignorar_conflito
        
    def _parse_user_availability(self, disp):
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
        ind = []
        for cod in self.genes:
            opcoes = self.gestor.oferta_processada[cod]
            
            indices_validos = []
            if not self.ignorar_conflito:
                for idx, turma in enumerate(opcoes):
                    if checar_compatibilidade_horario(turma['slots'], self.user_slots):
                        indices_validos.append(idx)
            else:
                indices_validos = list(range(len(opcoes)))
            
            peso_extra = 0
            if cod in CODIGOS_TCC or cod in CODIGOS_ESTAGIO: 
                peso_extra = 0.9 
            
            semestre = self.gestor.semestres_disciplinas.get(cod, 10)
            peso_semestre = max(0, (10 - semestre)) * 10 
            
            chance_inclusao = 0.4 + (peso_semestre / 100.0) + peso_extra
            
            if random.random() < chance_inclusao:
                if indices_validos:
                    ind.append(random.choice(indices_validos))
                else:
                    ind.append(-1)
            else:
                ind.append(-1)
        return ind

    def fitness(self, ind):
        score = 0
        ch_total = 0
        slots_ocupados = [] 
        disciplinas_count = 0
        periodos_selecionados = [] # [NOVO] Para rastrear períodos
        
        PENALIDADE_CONFLITO = 100000
        PENALIDADE_HORARIO = 100000
        
        if self.ignorar_conflito:
            PENALIDADE_HORARIO = 100 
            
        for i, gene in enumerate(ind):
            if gene == -1: continue
            
            cod = self.genes[i]
            turma = self.gestor.oferta_processada[cod][gene]
            
            # Coleta o período
            semestre_disc = self.gestor.semestres_disciplinas.get(cod, 10)
            periodos_selecionados.append(semestre_disc)
            
            # 1. Horário Usuário
            if not self.ignorar_conflito:
                if not checar_compatibilidade_horario(turma['slots'], self.user_slots):
                    score -= PENALIDADE_HORARIO
            
            # 2. Conflito Interno
            conflito_interno = False
            if turma['slots']: 
                for ts in turma['slots']:
                    for os in slots_ocupados:
                        if ts['dia'] == os['dia']:
                            if max(ts['inicio'], os['inicio']) < min(ts['fim'], os['fim']):
                                conflito_interno = True
                                break
                    if conflito_interno: break
                    slots_ocupados.append(ts)
            
            if conflito_interno:
                score -= PENALIDADE_CONFLITO
                
            # 3. Bonificação
            peso_critico = self.gestor.pesos_disciplinas.get(cod, 10)
            semestre = self.gestor.semestres_disciplinas.get(cod, 10)
            
            bonus_semestre = max(0, (12 - semestre)) * PESO_ANTIGUIDADE
            
            bonus_formatura = 0
            if cod in CODIGOS_TCC or cod in CODIGOS_ESTAGIO:
                bonus_formatura = PESO_FORMATURA

            score += (turma['ch'] * 5) + (peso_critico * PESO_CRITICIDADE) + bonus_semestre + bonus_formatura
            
            ch_total += turma['ch']
            disciplinas_count += 1
            
        # [NOVO] Lógica de Dispersão de Períodos
        if periodos_selecionados:
            min_p = min(periodos_selecionados)
            max_p = max(periodos_selecionados)
            diff = max_p - min_p
            
            # Se a diferença for maior que 4 (ex: periodo 1 e 7 juntos), penaliza MUITO
            if diff > 4:
                # Penalidade proporcional à violação
                score -= (diff - 4) * PESO_DISPERSAO

        if disciplinas_count > 0:
            if ch_total < CH_MINIMA_SEMESTRE: 
                # [AJUSTADO] Penalidade menor para CH baixa, pois a prioridade é a coerência de período
                score -= 200 
            if ch_total > CH_MAXIMA_SEMESTRE:
                score -= (ch_total - CH_MAXIMA_SEMESTRE) * 1000
            
        return score

    def executar(self):
        if not self.genes: return [], 0
        
        pop = [self.criar_individuo() for _ in range(TAMANHO_POPULACAO)]
        melhor_ind = None
        melhor_fit = -float('inf')
        
        for _ in range(NUM_GERACOES):
            fits = [(ind, self.fitness(ind)) for ind in pop]
            fits.sort(key=lambda x: x[1], reverse=True)
            
            if fits[0][1] > melhor_fit:
                melhor_fit = fits[0][1]
                melhor_ind = fits[0][0][:]
                
            nova_pop = [fits[0][0]] # Elitismo
            
            while len(nova_pop) < TAMANHO_POPULACAO:
                parent1 = random.choice(fits[:50])[0]
                parent2 = random.choice(fits[:50])[0]
                
                cut = random.randint(0, len(parent1)-1)
                child = parent1[:cut] + parent2[cut:]
                
                if random.random() < TAXA_MUTACAO:
                    idx = random.randint(0, len(child)-1)
                    opcoes = self.gestor.oferta_processada[self.genes[idx]]
                    
                    if child[idx] == -1:
                        indices_validos = [k for k, t in enumerate(opcoes) if checar_compatibilidade_horario(t['slots'], self.user_slots)]
                        if indices_validos:
                            child[idx] = random.choice(indices_validos)
                        else:
                            child[idx] = random.randint(0, len(opcoes)-1)
                    else:
                        child[idx] = -1 
                
                nova_pop.append(child)
            pop = nova_pop
            
        return melhor_ind, melhor_fit

    def decodificar(self, ind):
        if not ind: return [], 0
        plano = []
        ch = 0
        for i, gene in enumerate(ind):
            if gene != -1:
                cod = self.genes[i]
                turma = self.gestor.oferta_processada[cod][gene]
                
                obs = "OK"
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

def main():
    gestor = GestorAcademico(
        'planilhamento_extrato_integralizacao.xlsx',
        'mapa_oferta.xlsx',
        'percurso_curriculares.xlsx'
    )
    
    gestor.exportar_grafo_imagem()
    
    plano_geral = []
    semestre = 1
    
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
    
    while True:
        n_pend = len(gestor.disciplinas_pendentes)
        n_disp = len(gestor.oferta_processada)

        ch_concluida = sum(gestor.grafo_curso.nodes[c].get('ch', 60) for c in gestor.disciplinas_concluidas if c in gestor.grafo_curso)
        ch_a_cursar = gestor.ch_total_curso - ch_concluida
        print(f"\n>>> SEMESTRE {semestre} (Concluído: {ch_concluida}h | Restante: {ch_a_cursar}h)")

        if n_pend == 0:
            print(">>> PARABÉNS! Todas as disciplinas foram cursadas.")
            break
            
        if n_disp == 0:
            print(">>> ALERTA: Nenhuma disciplina disponível (Travas de Pré-requisitos ou Falta de Oferta).")
            break
            
        otimizador = OtimizadorGenetico(gestor, DISPONIBILIDADE_USUARIO)
        melhor_ind, fit = otimizador.executar()
        plano, ch = otimizador.decodificar(melhor_ind)
        
        if not plano:
            print("    ! Aviso: Nenhuma disciplina coube nos horários livres.")
            print("    ! Tentando Modo Teimoso (Ignorando conflitos de agenda)...")
            otimizador_forcado = OtimizadorGenetico(gestor, DISPONIBILIDADE_USUARIO, ignorar_conflito=True)
            melhor_ind, fit = otimizador_forcado.executar()
            plano, ch = otimizador_forcado.decodificar(melhor_ind)
        
        if not plano:
            print(">>> ERRO CRÍTICO: Não foi possível alocar nada.")
            break
            
        print("-" * 90)
        print(f"{'CÓDIGO':<8} {'PER.':<5} {'TURMA':<5} {'NOME':<35} {'HORÁRIO'}")
        print("-" * 90)
        cursadas_neste_ciclo = []
        for p in sorted(plano, key=lambda x: str(x['Horários'])):
            print(f"{p['Código']:<8} {p['Período']:<5} {p['Turma']:<5} {p['Nome'][:35]:<35} {p['Horários']}")
            
            row = p.copy()
            row['Semestre Sugerido'] = semestre
            plano_geral.append(row)
            cursadas_neste_ciclo.append(p['Código'])
            
        print(f"    Total: {ch} horas")
        
        gestor.registrar_conclusao(cursadas_neste_ciclo)
        
        semestre += 1
        if semestre > 20:
            print(">>> Limite de semestres atingido.")
            break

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

    if plano_geral:
        df = pd.DataFrame(plano_geral)
        cols = ['Semestre Sugerido', 'Código', 'Período', 'Nome', 'Turma', 'Horários', 'CH', 'Observação', 'Professor']
        cols = [c for c in cols if c in df.columns]
        df[cols].to_excel('plano_estudos_final.xlsx', index=False)
        print(f"\nArquivo gerado: plano_estudos_final.xlsx")

if __name__ == "__main__":
    main()