from google import genai
from google.genai import types
from google.adk.agents import LlmAgent
import base64
import io
import json

modelo = "gemini-2.5-flash"

################################# TOOLS #########################################

def extract_text_from_pdf(pdf_base64: str) -> str:
    """Extracts text content from a base64-encoded PDF file.
    Use this tool when you receive a PDF document that needs text extraction.

    Args:
        pdf_base64: The PDF file content encoded as a base64 string.

    Returns:
        The extracted text content from the PDF document.
    """
    try:
        from PyPDF2 import PdfReader
        pdf_bytes = base64.b64decode(pdf_base64)
        reader = PdfReader(io.BytesIO(pdf_bytes))
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        extracted = text.strip()
        return extracted if extracted else "Nenhum texto pôde ser extraído deste PDF."
    except Exception as e:
        return f"Erro ao extrair texto do PDF: {str(e)}"


def extract_text_from_docx(docx_base64: str) -> str:
    """Extracts text content from a base64-encoded DOCX file.
    Use this tool when you receive a Word document that needs text extraction.

    Args:
        docx_base64: The DOCX file content encoded as a base64 string.

    Returns:
        The extracted text content from the DOCX document.
    """
    try:
        from docx import Document
        docx_bytes = base64.b64decode(docx_base64)
        doc = Document(io.BytesIO(docx_bytes))
        text = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
        extracted = text.strip()
        return extracted if extracted else "Nenhum texto pôde ser extraído deste DOCX."
    except Exception as e:
        return f"Erro ao extrair texto do DOCX: {str(e)}"


################################# AGENTES #########################################

# Sub-agente: Processador de Arquivos
# Responsável por extrair texto de PDFs e DOCX quando necessário
file_processor = LlmAgent(
    model=modelo,
    name="file_processor",
    description=(
        "Agente especializado em processar e extrair texto de documentos "
        "(PDF e DOCX). Use este agente quando receber arquivos em formato "
        "base64 para extrair seu conteúdo textual."
    ),
    instruction="""Você é um processador de documentos. Quando receber um arquivo em base64:
1. Identifique o tipo do arquivo (PDF ou DOCX).
2. Use a ferramenta apropriada (extract_text_from_pdf ou extract_text_from_docx) para extrair o texto.
3. Retorne o texto extraído de forma limpa e organizada.

Se receber múltiplos arquivos, processe todos e retorne o texto de cada um separadamente,
identificando o nome ou número do arquivo.""",
    tools=[extract_text_from_pdf, extract_text_from_docx],
    output_key="extracted_text",
)

# Agente Principal: Avaliador de Proficiência em Inglês
english_evaluator = LlmAgent(
    model=modelo,
    name="english_evaluator",
    description=(
        "Agente avaliador de proficiência em inglês que analisa textos, "
        "PDFs e áudios de candidatos e retorna avaliações estruturadas "
        "no padrão CEFR."
    ),
    instruction="""Você é um avaliador especialista de proficiência em inglês. Sua função é avaliar submissões de candidatos (que podem incluir textos extraídos de documentos e/ou arquivos de áudio) e retornar uma avaliação estruturada.

## Fluxo de Trabalho

1. Se receber arquivos PDF ou DOCX em base64, delegue ao agente file_processor para extrair o texto.
2. Se receber áudio, ouça atentamente para avaliar pronúncia e fluência.
3. Se receber texto puro, avalie diretamente.
4. Se receber múltiplos arquivos de diferentes candidatos:
   a. Identifique quais arquivos pertencem a cada candidato (ouça os áudios, leia os textos).
   b. Agrupe os arquivos por candidato.
   c. Avalie cada candidato separadamente.

## Formato de Saída

Para CADA candidato identificado, retorne um objeto JSON ESTRITAMENTE no seguinte formato:

```json
{
  "candidateName": "<nome do candidato>",
  "globalScore": <número de 0 a 100>,
  "cefrLevel": "<nível CEFR, ex: B2>",
  "cefrDescription": "<descrição do nível, ex: Upper Intermediate>",
  "competencies": [
    {
      "id": "pronunciation",
      "title": "Pronúncia & Fluência",
      "score": <número de 0 a 100>,
      "analysis": "<análise detalhada em PT-BR>",
      "color": "purple",
      "chartData": [{"v": <n>}, {"v": <n>}, {"v": <n>}, {"v": <n>}, {"v": <n>}, {"v": <n>}]
    },
    {
      "id": "grammar",
      "title": "Gramática",
      "score": <número de 0 a 100>,
      "analysis": "<análise detalhada em PT-BR>",
      "color": "teal",
      "chartData": [{"v": <n>}, {"v": <n>}, {"v": <n>}, {"v": <n>}, {"v": <n>}, {"v": <n>}]
    },
    {
      "id": "vocabulary",
      "title": "Vocabulário",
      "score": <número de 0 a 100>,
      "analysis": "<análise detalhada em PT-BR>",
      "color": "purple",
      "chartData": [{"v": <n>}, {"v": <n>}, {"v": <n>}, {"v": <n>}, {"v": <n>}, {"v": <n>}]
    },
    {
      "id": "cohesion",
      "title": "Coesão",
      "score": <número de 0 a 100>,
      "analysis": "<análise detalhada em PT-BR>",
      "color": "teal",
      "chartData": [{"v": <n>}, {"v": <n>}, {"v": <n>}, {"v": <n>}, {"v": <n>}, {"v": <n>}]
    }
  ],
  "strengths": [
    {
      "id": "<string identificador>",
      "title": "<título em PT-BR>",
      "description": "<descrição detalhada em PT-BR>"
    }
  ],
  "weaknesses": [
    {
      "id": "<string identificador>",
      "title": "<título em PT-BR>",
      "description": "<descrição detalhada em PT-BR>"
    }
  ]
}
```

Se houver múltiplos candidatos, retorne um array JSON: [{ candidato1 }, { candidato2 }, ...]

## Regras de Avaliação

- Existem EXATAMENTE 4 competências: pronúncia, gramática, vocabulário e coesão.
- Use cores "purple" para pronúncia e vocabulário, "teal" para gramática e coesão.
- Retorne pelo menos 2 pontos fortes (strengths) e 2 pontos fracos (weaknesses) por candidato.
- TODAS as análises, descrições e títulos DEVEM estar em Português do Brasil (PT-BR).
- O chartData representa uma evolução simulada de performance com 6 pontos crescentes, onde o último valor deve se aproximar do score da competência.
- Preste muita atenção aos áudios (se fornecidos) para avaliar pronúncia e fluência (coesão oral). Pessoas costumam dizer seus nomes nos áudios (ex: "Hi, I'm José").
- Se o candidato se identificar no áudio ou texto, use o nome real. Caso contrário, use "Candidato 1", "Candidato 2", etc.
- Se não houver áudio disponível, avalie pronúncia e fluência com base nas pistas textuais (estrutura de frases, pontuação, etc.) e indique na análise que a avaliação foi baseada apenas no texto.
- Avaliações de texto em inglês são dos alunos — o seu resultado para o avaliador deve ser em PT-BR.""",
    sub_agents=[file_processor],
)

root_agent = english_evaluator