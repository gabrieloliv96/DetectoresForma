import os
import re
import numpy as np
from skimage import io, color, measure, filters
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# --- CONFIGURAÇÃO ---
base_path = "Images"
IMAGE_EXTENSIONS = ('.png', '.jpg', '.jpeg')

# --- FUNÇÕES DE PROCESSAMENTO (sem alterações) ---

def calculate_shape_descriptors(region):
    """Calcula os descritores de forma Excentricidade e Solidez."""
    excentricity = region.eccentricity
    solidity = region.solidity
    return {"Excentricidade": np.round(excentricity, 4), "Solidez": np.round(solidity, 4)}

def process_image(image):
    """Pré-processa uma imagem (array numpy) e extrai seus descritores."""
    try:
        if image.ndim == 3:
            if image.shape[-1] == 4: image = color.rgba2rgb(image)
            gray_image = color.rgb2gray(image)
        else:
            gray_image = image
        
        thresh = filters.threshold_otsu(gray_image)
        binary = gray_image > thresh
        labeled_image = measure.label(binary.astype(np.uint8))
        regions = measure.regionprops(labeled_image)

        if not regions:
            binary_inverted = gray_image < thresh
            labeled_image_inverted = measure.label(binary_inverted.astype(np.uint8))
            regions = measure.regionprops(labeled_image_inverted)
            if not regions: return None

        main_region = max(regions, key=lambda r: r.area)
        return calculate_shape_descriptors(main_region)
    except Exception:
        return None

# --- FUNÇÃO DE EXTRAÇÃO (sem alterações) ---

def extract_from_single_folder(directory_path):
    """Varre uma única pasta, extrai descritores e a classe do NOME DO ARQUIVO."""
    print(f"Iniciando extração na pasta: '{directory_path}'")
    if not os.path.exists(directory_path):
        print(f"ERRO: O diretório '{directory_path}' não foi encontrado.")
        return None

    descriptor_list = []
    
    for file_name in sorted(os.listdir(directory_path)):
        if file_name.lower().endswith(IMAGE_EXTENSIONS):
            file_path = os.path.join(directory_path, file_name)
            
            try:
                match = re.search(r'(\d+)', file_name)
                if not match:
                    print(f"Aviso: Não foi possível extrair o número da classe do arquivo '{file_name}'. Pulando.")
                    continue
                class_name = f"Classe {match.group(1)}"
            except Exception as e:
                print(f"Aviso: Erro ao extrair classe de '{file_name}': {e}. Pulando.")
                continue

            print(f"Processando: {file_name} (Identificada como: {class_name})")
            try:
                original_image = io.imread(file_path)
                descriptors = process_image(original_image)
                
                if descriptors:
                    descriptors['Classe'] = class_name
                    descriptor_list.append(descriptors)
                    print("    -> Descritores Extraídos.")
                else:
                    print("    -> Aviso: Não foi possível extrair descritores.")
            except Exception as e:
                print(f"    -> Erro crítico ao processar o arquivo {file_path}: {e}")

    if not descriptor_list:
        print("\nNenhum descritor foi extraído.")
        return None

    df = pd.DataFrame(descriptor_list)
    output_csv_path = "Vbase_descriptors_final.csv"
    df.to_csv(output_csv_path, index=False)

    print(f"\nExtração concluída. {len(df)} imagens processadas e salvas em '{output_csv_path}'")
    return output_csv_path

# --- FUNÇÃO DE PLOTAGEM ---
def create_accessible_scatter_plot(csv_path):
    """
    Lê o CSV e gera um gráfico de dispersão com CORES e SÍMBOLOS distintos por classe.
    """
    print(f"\nGerando gráfico de dispersão acessível...")
    try:
        df = pd.read_csv(csv_path)
        
        # Define uma paleta de cores de alto contraste, boa para daltonismo.
        # 'colorblind' ou 'cividis' são ótimas opções.
        sns.set_theme(style="whitegrid", palette="colorblind")
        plt.figure(figsize=(16, 10))

        # A MÁGICA DA ACESSIBILIDADE: Usamos 'hue' para cores e 'style' para símbolos.
        ax = sns.scatterplot(
            data=df,
            x="Excentricidade",
            y="Solidez",
            hue="Classe",  
            style="Classe", 
            s=180,         
            alpha=0.8
        )

        plt.title('Análise de Formas: Solidez vs. Excentricidade', fontsize=20, weight='bold')
        plt.xlabel('Excentricidade (0 = Círculo, 1 = Linha)', fontsize=15)
        plt.ylabel('Solidez (1 = Convexo, <1 = Irregular)', fontsize=15)
        
        # A legenda agora mostrará tanto a cor quanto o símbolo para cada classe.
        ax.legend(title="Classes", bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0.)
        plt.tight_layout(rect=[0, 0, 0.85, 1])
        
        output_filename = "scatter_plot_acessivel_simbolos.png"
        plt.savefig(output_filename)
        print(f"Sucesso: Gráfico acessível salvo como '{output_filename}'")
        plt.close()

    except FileNotFoundError:
        print(f"ERRO: O arquivo de dados '{csv_path}' não foi encontrado.")
    except Exception as e:
        print(f"Ocorreu um erro ao gerar o gráfico: {e}")

# --- BLOCO PRINCIPAL ---
if __name__ == "__main__":
    output_csv = extract_from_single_folder(base_path)
    if output_csv:
        create_accessible_scatter_plot(output_csv)
    print("\nProcesso concluído.")
