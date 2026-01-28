import seaborn as sns
import matplotlib.pyplot as plt
def plot_attention(attention, tokens):
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        attention,
        xticklabels=tokens,
        yticklabels=tokens,
        cmap="viridis",
        annot=True
    )
    plt.xlabel("Key Tokens")
    plt.ylabel("Query Tokens")
    plt.title("Self-Attention Heatmap")
    plt.show()