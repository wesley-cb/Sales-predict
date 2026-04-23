import pandas as pd
import numpy as np
from prophet import Prophet
import logging
import warnings

# 🔇 Silenciar logs e avisos
logging.getLogger("cmdstanpy").disabled = True
warnings.filterwarnings("ignore")

# ==========================================
# 1. CARREGAR DADOS
# ==========================================
# Certifique-se de que a planilha tem as colunas 'produto', 'data' e 'quantidade'
df = pd.read_excel("historico_vendas.xlsx")

df.columns = df.columns.str.strip().str.lower()
df["data"] = pd.to_datetime(df["data"])

# ==========================================
# 2. AGRUPAR POR MÊS
# ==========================================
df = (
    df.groupby(
        ["produto", pd.Grouper(key="data", freq="MS")]
    )["quantidade"]
    .sum()
    .reset_index()
)


# ==========================================
# MÉDIA EXPONENCIAL FORTE (FOCO NO RECENTE)
# ==========================================
def media_recente(serie):
    if len(serie) == 0:
        return 0
    pesos = np.exp(np.linspace(0.5, 2, len(serie)))
    return np.average(serie, weights=pesos)


# ==========================================
# CROSTON SIMPLIFICADO
# ==========================================
def croston_simples(serie):
    demanda_pos = serie[serie > 0]

    if len(demanda_pos) == 0:
        return 0

    tamanho_medio = demanda_pos.mean()
    intervalo = len(serie) / len(demanda_pos)

    return tamanho_medio / intervalo


# ==========================================
# 3. FUNÇÃO DE PREVISÃO PRINCIPAL
# ==========================================
def prever_proximo_mes(dados_produto_completo, nome_produto):
    # Mantém o histórico completo intacto para o Prophet
    dados_produto = dados_produto_completo.copy()

    if dados_produto["quantidade"].mean() == 0:
        return None

    # 🔥 DADOS RECENTES (Últimos 12 meses) para métricas de volatilidade e tendência
    dados_recentes = dados_produto.tail(12)

    # Evita divisão por zero no CV
    media_recente_val = dados_recentes["quantidade"].mean() + 0.0001
    cv = dados_recentes["quantidade"].std() / media_recente_val
    zero_ratio = (dados_recentes["quantidade"] == 0).mean()

    ultimos_4 = dados_recentes["quantidade"].tail(4)
    ultimos_3 = dados_recentes["quantidade"].tail(3)

    media_3 = ultimos_3.mean()
    media_4 = ultimos_4.mean()
    media_p = media_recente(ultimos_4)

    proximo_mes = dados_produto["data"].max() + pd.DateOffset(months=1)

    # ==========================================
    # 🔥 TENDÊNCIA E BANDAS DINÂMICAS
    # ==========================================
    tendencia = (media_3 / media_4) if media_4 != 0 else 1

    # Espalhamento dinâmico: Produtos mais instáveis têm bandas maiores
    fator_min = 1 - (cv * 0.5)
    fator_max = 1 + (cv * 0.5)
    fator_min = max(0.5, fator_min)  # Limita a queda máxima a 50% na banda inferior

    # ==========================================
    # 🔴 INTERMITENTE
    # ==========================================
    if zero_ratio > 0.4:
        previsao_bruta = croston_simples(dados_recentes["quantidade"])
        previsao_min = previsao_bruta * fator_min
        previsao_max = previsao_bruta * fator_max

    # ==========================================
    # 🔴 INSTÁVEL
    # ==========================================
    elif cv > 0.8:
        previsao_bruta = media_3
        previsao_min = previsao_bruta * fator_min
        previsao_max = previsao_bruta * fator_max

    # ==========================================
    # 🟡 MÉDIO
    # ==========================================
    elif cv > 0.3:
        previsao_bruta = media_p
        previsao_min = previsao_bruta * fator_min
        previsao_max = previsao_bruta * fator_max

    # ==========================================
    # 🟢 ESTÁVEL (Prophet com Histórico Completo)
    # ==========================================
    else:
        prophet_df = dados_produto.rename(columns={
            "data": "ds",
            "quantidade": "y"
        }).copy()

        # O Prophet precisa de pelo menos 24 meses para entender sazonalidade anual
        if len(prophet_df) >= 24:
            modelo = Prophet(
                yearly_seasonality=True,
                weekly_seasonality=False,
                daily_seasonality=False,
                seasonality_mode="multiplicative",
                changepoint_prior_scale=0.05
            )

            modelo.fit(prophet_df)
            futuro = modelo.make_future_dataframe(periods=1, freq="MS")
            previsao_df = modelo.predict(futuro)

            yhat = max(0, previsao_df.iloc[-1]["yhat"])
            yhat_lower = max(0, previsao_df.iloc[-1]["yhat_lower"])
            yhat_upper = max(0, previsao_df.iloc[-1]["yhat_upper"])

            # Mescla a predição do Prophet com o peso recente
            previsao_bruta = (yhat * 0.6) + (media_p * 0.4)
            previsao_min = max(0, yhat_lower)
            previsao_max = yhat_upper
        else:
            # Fallback se não tiver 24 meses de dados
            previsao_bruta = media_p
            previsao_min = previsao_bruta * fator_min
            previsao_max = previsao_bruta * fator_max

    # ==========================================
    # 🔥 NOVA REGRA DA SUPERAÇÃO V2 (Calibrada com Dados Reais)
    # ==========================================
    margem_seguranca = previsao_bruta * 1.2

    if cv > 0.90:
        # Trava de Segurança: Se a volatilidade for insana, ignore a tendência e proteja o caixa.
        # Corrige perfeitamente o produto 7121 e absorve choques severos.
        previsao_final = previsao_min
        motivo_ajuste = "Extrema Volatilidade (Min)"

    elif tendencia >= 1.10:
        # Crescimento Forte: Não tente adivinhar o teto. Proteja o estoque.
        # Funciona bem para o 5714 e o 6496.
        # Trade-off: Pode sobrar estoque em picos falsos (6966), mas evita ruptura crítica.
        previsao_final = margem_seguranca if margem_seguranca > previsao_max else previsao_max
        motivo_ajuste = "Crescimento Forte (Seguro/Max)"

    elif 0.85 <= tendencia <= 0.98 and cv < 0.55:
        # Resfriamento Lento: O produto perde tração, mas o modelo não enxerga rápido.
        # A mínima acerta quase cravado. Funciona para o 3739, 7912 e 7913.
        previsao_final = previsao_min
        motivo_ajuste = "Resfriamento (Min)"

    elif 0.98 < tendencia < 1.10 and cv < 0.45:
        # Tração Constante: Produto confiável com volatilidade controlada.
        # Funciona muito bem para o 7127 e 8440.
        previsao_final = margem_seguranca if margem_seguranca > previsao_max else previsao_max
        motivo_ajuste = "Tração Constante (Seguro)"

    else:
        # O Caos (Quedas fortes ou Volatilidade Média/Alta não-extrema)
        # Tentar adivinhar repiques aqui falhou na prática. A melhor aposta
        # para não acumular estoque inútil é seguir a matemática pura.
        # Funciona bem para: 5930, 6499, 8453 e 8454.
        previsao_final = previsao_bruta
        motivo_ajuste = "Padrão"

    # ==========================================
    # 📦 ESTOQUE SEGURO
    # ==========================================
    # Desacopla o estoque seguro da previsão máxima cega
    if tendencia > 1.0:
        estoque_seguro = previsao_max  # Em alta, protege com o máximo
    else:
        estoque_seguro = previsao_final * 1.2  # Em queda/estabilidade, protege com margem sobre a previsão final

    return {
        "produto": nome_produto,
        "mes_previsto": proximo_mes,
        "previsao_final": round(previsao_final, 0),
        "previsao_min": round(previsao_min, 0),
        "previsao_max": round(previsao_max, 0),
        "estoque_seguro": round(estoque_seguro, 0),
        "cv": round(cv, 2),
        "zero_ratio": round(zero_ratio, 2),
        "tendencia": round(tendencia, 2),
        "regra_aplicada": motivo_ajuste
    }


# ==========================================
# 4. FILTRAR PRODUTOS E RODAR
# ==========================================
df_total = df.groupby("produto")["quantidade"].sum().reset_index()
produtos_validos = df_total[df_total["quantidade"] > 10]["produto"]

df = df[df["produto"].isin(produtos_validos)]

resultados = []

print("Iniciando previsão...")
for produto in df["produto"].unique():

    dados_produto = df[df["produto"] == produto].copy()

    # Exige pelo menos 6 meses de dados para tentar qualquer previsão
    if len(dados_produto) < 6:
        continue

    resultado = prever_proximo_mes(dados_produto, produto)

    if resultado:
        resultados.append(resultado)

# ==========================================
# 5. RESULTADO FINAL E SALVAMENTO
# ==========================================
resultado_df = pd.DataFrame(resultados)

# Ordenar por CV para facilitar a visualização dos mais problemáticos primeiro
resultado_df = resultado_df.sort_values(by="cv", ascending=False)

print("\nPrévia dos Resultados:")
print(resultado_df.head(10))

resultado_df.to_excel("previsao_proximo_mes_ajustada.xlsx", index=False)
print("\n✅ Arquivo salvo com sucesso: previsao_proximo_mes_ajustada.xlsx")