import os
import numpy as np
from skimage import io, color, measure, filters, draw
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shutil

# --- CONFIGURAÇÃO ---
# O caminho base onde as imagens estão localizadas.
# O código espera uma estrutura como:
# Images/
#   ├── classe_1/
#   │   ├── img1.png
#   │   └── img2.png
#   └── classe_2/
#       ├── img3.png
#       └── ...
base_path = "Images"

# Lista de extensões de arquivo de imagem a serem processadas.
IMAGE_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif')

# --- FUNÇÕES DE PROCESSAMENTO DE IMAGEM ---

def calculate_shape_descriptors(region):
    """
    Calcula um conjunto expandido de descritores de forma a partir de uma região.
    """
    # Descritores básicos extraídos diretamente de regionprops
    area = region.area
    perimeter = region.perimeter
    excentricity = region.eccentricity
    solidity = region.solidity
    major_axis = region.major_axis_length
    minor_axis = region.minor_axis_length

    # Tratamento para evitar divisão por zero em formas degeneradas (pontos, linhas)
    if perimeter == 0 or major_axis == 0 or minor_axis == 0 or area == 0:
        return None

    # Descritores derivados calculados a partir das propriedades básicas
    circularity = (4 * np.pi * area) / (perimeter ** 2)
    elongation = major_axis / minor_axis
    roundness = (4 * area) / (np.pi * major_axis ** 2)
    compactness = (perimeter ** 2) / area
    perimeter_area_ratio = perimeter / area

    descriptors = {
        "Area": area,
        "Perimetro": np.round(perimeter, 4),
        "Excentricidade": np.round(excentricity, 4),
        "Circularidade": np.round(circularity, 4),
        "Solidez": np.round(solidity, 4),
        "Alongamento": np.round(elongation, 4),
        "Redondeza": np.round(roundness, 4),
        "Compacidade": np.round(compactness, 4),
        "Perimetro_Area_Ratio": np.round(perimeter_area_ratio, 4),
    }
    return descriptors

def process_image(image_path):
    """
    Carrega, pré-processa e extrai descritores de forma de um único arquivo de imagem.
    """
    try:
        image = io.imread(image_path)
        
        # Converte para escala de cinza, lidando com canais RGB e RGBA
        if image.ndim == 3:
            if image.shape[-1] == 4:
                image = color.rgba2rgb(image)
            gray_image = color.rgb2gray(image)
        else:
            gray_image = image
        
        # Binarização automática com limiar de Otsu
        thresh = filters.threshold_otsu(gray_image)
        binary = gray_image > thresh
        
        # Rotulagem para encontrar objetos/regiões
        labeled_image = measure.label(binary.astype(np.uint8))
        regions = measure.regionprops(labeled_image)

        # Fallback: Se nenhum objeto for encontrado, tenta inverter a binarização
        if not regions:
            binary_inverted = gray_image < thresh
            labeled_image_inverted = measure.label(binary_inverted.astype(np.uint8))
            regions = measure.regionprops(labeled_image_inverted)
            if not regions:
                print(f"    -> Aviso: Nenhum objeto encontrado em '{os.path.basename(image_path)}'.")
                return None

        # Foca na maior região para evitar ruído
        main_region = max(regions, key=lambda r: r.area)
        
        return calculate_shape_descriptors(main_region)

    except Exception as e:
        print(f"    -> Erro ao processar a imagem {os.path.basename(image_path)}: {e}")
        return None

def iterate_and_extract(directory_path):
    """
    Itera sobre o diretório, extrai descritores e a classe de cada imagem.
    """
    print(f"Iniciando a extração de descritores no diretório: {directory_path}")
    if not os.path.exists(directory_path):
        print(f"Erro: O diretório '{directory_path}' não foi encontrado.")
        return None

    all_descriptors = []
    for root, _, files in os.walk(directory_path):
        for file in sorted(files): # Ordena para consistência
            if file.lower().endswith(IMAGE_EXTENSIONS):
                file_path = os.path.join(root, file)
                
                # Extrai o nome da classe do nome do diretório pai
                class_name = os.path.basename(root)
                
                print(f"\nProcessando: {file} (Classe: {class_name})")
                
                descriptors = process_image(file_path)
                
                if descriptors:
                    descriptors['File_Path'] = file_path
                    descriptors['Classe'] = class_name
                    all_descriptors.append(descriptors)
                    print("    -> Descritores extraídos com sucesso.")

    if not all_descriptors:
        print("\nNenhum descritor foi extraído. O arquivo CSV não será gerado.")
        return None

    # Converte a lista de dicionários em um DataFrame do Pandas
    df = pd.DataFrame(all_descriptors)
    
    # Reordena as colunas para melhor legibilidade
    cols = ['File_Path', 'Classe'] + [col for col in df.columns if col not in ['File_Path', 'Classe']]
    df = df[cols]

    output_csv_path = "Vbase_shape_descriptors_com_classes.csv"
    df.to_csv(output_csv_path, index=False)
    print(f"\n--- Resumo da Extração ---")
    print(f"Total de imagens processadas com sucesso: {len(df)}")
    print(f"Descritores salvos em: '{output_csv_path}'")
    
    return output_csv_path

# --- FUNÇÃO DE VISUALIZAÇÃO ---

def create_scatter_plot(csv_path, x_axis, y_axis, color_by='Classe'):
    """
    Lê um arquivo CSV e gera um gráfico de dispersão, colorindo os pontos por classe.
    """
    print(f"\nGerando gráfico: '{y_axis}' vs. '{x_axis}'...")
    try:
        df = pd.read_csv(csv_path)
        
        sns.set_theme(style="whitegrid")
        plt.figure(figsize=(14, 9))
        
        # Cria o gráfico de dispersão usando seaborn, que lida com a legenda de cores automaticamente
        ax = sns.scatterplot(
            data=df,
            x=x_axis,
            y=y_axis,
            hue=color_by, # Colore os pontos com base na coluna 'Classe'
            palette='viridis', # Um bom mapa de cores para distinção
            s=120, # Tamanho dos pontos
            alpha=0.8
        )
        
        plt.title(f'Descritores de Forma: {y_axis} vs. {x_axis}', fontsize=18, weight='bold')
        plt.xlabel(x_axis, fontsize=14)
        plt.ylabel(y_axis, fontsize=14)
        
        # Move a legenda para fora do gráfico para não obstruir os pontos
        ax.legend(title=color_by, bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0)
        plt.tight_layout(rect=[0, 0, 0.85, 1]) # Ajusta o layout para caber a legenda
        
        output_image_path = f"scatter_plot_{y_axis}_vs_{x_axis}.png"
        plt.savefig(output_image_path)
        print(f"Sucesso: Gráfico salvo como '{output_image_path}'")
        plt.close() # Fecha a figura para liberar memória

    except FileNotFoundError:
        print(f"Erro: O arquivo de dados '{csv_path}' não foi encontrado.")
    except Exception as e:
        print(f"Ocorreu um erro ao gerar o gráfico: {e}")

# --- BLOCO DE EXECUÇÃO PRINCIPAL ---

if __name__ == "__main__":
    # Etapa 1: Extrair descritores e classes de todas as imagens.
    output_csv = iterate_and_extract(base_path)
    
    # Etapa 2: Se a extração foi bem-sucedida, gerar os 3 gráficos de dispersão.
    if output_csv:
        print("\n--- Iniciando Geração de Gráficos ---")
        
        # Combinação 1: A mais recomendada (Alongamento vs. Irregularidade)
        create_scatter_plot(output_csv, x_axis='Excentricidade', y_axis='Solidez')
        
        # Combinação 2: Alternativa forte (Circularidade vs. Alongamento)
        create_scatter_plot(output_csv, x_axis='Circularidade', y_axis='Alongamento')
        
        # Combinação 3: Focada em complexidade de contorno
        create_scatter_plot(output_csv, x_axis='Solidez', y_axis='Perimetro_Area_Ratio')
        
        print("\nProcesso concluído.")

