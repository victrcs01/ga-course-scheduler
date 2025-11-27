# Otimizador de Grade Curricular com Algoritmo Genético

## Descrição

Este projeto utiliza um Algoritmo Genético para otimizar a grade curricular de um aluno, sugerindo um plano de estudos semestre a semestre. O objetivo é levar o aluno da sua situação atual até a formatura da forma mais eficiente possível, respeitando pré-requisitos, disponibilidade de horários, carga horária e outras regras de negócio.

A ferramenta gera um plano de estudos em formato `.xlsx` e uma imagem `.png` que representa o fluxograma do curso com o progresso do aluno.

## Instalação

Antes de executar, é necessário instalar as dependências do Python.

1.  **Crie um ambiente virtual (recomendado):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # No Windows: venv\Scripts\activate
    ```

2.  **Instale as dependências:**
    ```bash
    pip install pandas numpy networkx matplotlib
    ```

## Arquivos de Entrada

O sistema precisa de três arquivos `.xlsx` com dados específicos:

1.  `planilhamento_extrato_integralizacao.xlsx`: O histórico escolar completo do aluno. Deve conter, no mínimo, as colunas `Código`, `Situação` e `CH` (Carga Horária).
2.  `mapa_oferta.xlsx`: A lista de disciplinas e turmas ofertadas para o semestre. Deve conter `Código`, `Título`, `Horário`, `CH` e `Professores`.
3.  `percurso_curriculares.xlsx`: As regras do curso, incluindo os pré-requisitos de cada disciplina. Deve conter `Atividade Acadêmica` e `Pré-requisitos`.

## Arquivos de Saída

Ao ser executado, o script gera dois arquivos:

1.  `plano_estudos_final.xlsx`: O resultado final da otimização. É um plano de estudos detalhado, sugerindo quais disciplinas cursar em cada semestre. Disciplinas que não puderam ser alocadas são listadas ao final com um diagnóstico.
2.  `fluxograma_curso.png`: Uma representação visual do grafo de pré-requisitos do curso. As disciplinas são coloridas de acordo com seu status:
    *   **Verde:** Concluída
    *   **Azul:** Pendente e disponível
    *   **Vermelho:** Pendente e "crítica" (libera muitas outras matérias)
    *   **Amarelo:** TCC ou Estágio

## Como Usar

1.  **Prepare os arquivos de entrada:** Certifique-se de que os três arquivos `.xlsx` estão presentes no mesmo diretório do script `main.py` e populados com os dados corretos.

2.  **Configure suas preferências:** Abra o arquivo `main.py` e ajuste a seção `CONFIGURAÇÕES DO USUÁRIO` de acordo com suas necessidades:
    *   `DISPONIBILIDADE_USUARIO`: Defina os seus horários livres para cada dia da semana.
    *   `CH_MINIMA_SEMESTRE` e `CH_MAXIMA_SEMESTRE`: Defina os limites de carga horária por semestre.
    *   `PCT_MIN_TCC` e `PCT_MIN_ESTAGIO`: Ajuste o percentual de conclusão do curso necessário para liberar TCC e Estágio.
    *   **Parâmetros do Algoritmo Genético e Pesos de Otimização**: Usuários avançados podem ajustar os pesos para priorizar diferentes aspectos (ex: cursar matérias mais antigas vs. matérias mais críticas).

3.  **Execute o script:**
    ```bash
    python main.py
    ```

Aguarde a conclusão do processo. O terminal exibirá o progresso da simulação semestre a semestre, e os arquivos de saída serão gerados no final.
