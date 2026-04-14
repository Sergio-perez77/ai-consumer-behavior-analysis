import pandas as pd 
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

#cargo datos:
df = pd.read_csv("consumer_ai_data.csv")

print("\nPrimeras filas")
print(df.head())

#kpis:
total_customers = len(df)

conversion_rate = (
    (df["Purchase_Completed"] == "Yes").sum()/ total_customers
) * 100

avg_purchase = df["Purchase_Amount"].mean()
avg_trust = df["Trust_Score"].mean()
avg_satisfaction = df["Satisfaction_Score"].mean()

print(f"\nTotal clientes: {total_customers}")
print(f"Tasa de conversión: {conversion_rate:.2f}%")
print(f"compra promedio: ${avg_purchase:.2f}")
print(f"puntaje de confianza promedio: {avg_trust:.2f}")
print(f"puntaje de satisfacción promedio: {avg_satisfaction:.2f}")  

#insight por grupo etario:
conversion_by_age = df.groupby("AgeGroup")["Purchase_Completed"].apply(lambda x: (x == "Yes").mean() * 100)

print("\nTasa de conversión por grupo etario:")
print(conversion_by_age)

#insight por uso de IA:
avg_purchase_by_ai = df.groupby("AI_Assistant_Used")["Purchase_Amount"].mean()

print("\nCompra promedio segun uso de IA:")
print(avg_purchase_by_ai)

#graficos:
conversion_by_ai = df.groupby("AI_Assistant_Used")["Purchase_Completed"].apply(lambda x: (x == "Yes").mean() * 100)

plt.figure(figsize=(8, 5))
plt.bar(conversion_by_ai.index, conversion_by_ai.values)
plt.title("Conversion segun uso de IA")
plt.xlabel("Uso de IA")
plt.ylabel("Conversion rate (%)")
plt.tight_layout()
plt.savefig("charts/conversion_ai,png")
plt.show()

plt.figure(figsize=(8, 5))
avg_purchase_by_ai.plot(kind="bar")
plt.title("Compra promedio segun uso de IA")
plt.xlabel("Uso de IA")
plt.ylabel("Monto promedio")
plt.tight_layout()
plt.savefig("charts/avg_purchase_ai.png")
plt.show()


#modelo predictivo:
encoder = LabelEncoder()

df["AI_Encoded"] = encoder.fit_transform(df["AI_Assistant_Used"])
df["Purchase_Encoded"] = encoder.fit_transform(df["Purchase_Completed"])

x = df[["Trust_Score", "Decision_Time_min", "AI_Encoded"]]
y = df["Purchase_Encoded"]

model = LogisticRegression()
model.fit(x, y)

prediction_data = pd.DataFrame({
    "Trust_Score": [9],
    "Decision_Time_min": [4],
    "AI_Encoded": [1]})
prediction = model.predict(prediction_data)

print("\nPrediccion nuevo cliente:")
print("compra" if prediction[0] == 1 else "no compra")

