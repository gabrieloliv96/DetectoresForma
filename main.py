import os
import numpy as np
from skimage import io, color, measure, filters, transform
from math import pi, sqrt
from scipy.spatial.distance import euclidean
import pandas as pd
import warnings
warnings.filterwarnings("ignore", message="Converting input from bool to <class 'numpy.uint8'> for compatibility.")
# O caminho base fornecido pelo usuário
base_path = "Images"

# Lista de extensões de arquivo de imagem comuns para filtrar
IMAGE_EXTENSIONS = ('.png')

def calculate_shape_descriptors(region):
    """
    Calcula um conjunto de descritores de forma a partir de uma região (label)
    identificada pelo scikit-image.
    """

    # 1. Descritores básicos
    area = region.area
    perimeter = region.perimeter

    # 2. Momentos de Inércia (para Excentricidade e Orientação)
    # Excentricidade: Razão entre os eixos maior e menor da elipse que tem os mesmos
    # segundos momentos que a região.
    # A excentricidade é calculada automaticamente pelo regionprops
    excentricity = region.eccentricity

    # 3. Circularidade (ou Fator de Forma)
    # Circularidade = 4 * pi * Area / (Perímetro^2)
    # O valor é 1 para um círculo perfeito e menor que 1 para outras formas.
    if perimeter > 0:
        circularity = (4 * pi * area) / (perimeter ** 2)
    else:
        circularity = 0.0

    # 4. Solidez (Solididade)
    # Solidez = Area / Area_Convex_Hull
    # Area_Convex_Hull é a área do menor polígono convexo que contém a região.
    solidity = region.solidity

    # 5. Alongamento (Aspect Ratio)
    # Alongamento = Eixo Maior / Eixo Menor
    # O scikit-image fornece 'major_axis_length' e 'minor_axis_length'
    if region.minor_axis_length > 0:
        elongation = region.major_axis_length / region.minor_axis_length
    else:
        elongation = 0.0

    # 6. Redondeza (Roundness)
    # Redondeza = (4 * Area) / (pi * EixoMaior^2)
    # É uma medida de quão próxima a forma está de um círculo (valor 1).
    major_axis_length = region.major_axis_length
    if major_axis_length > 0:
        roundness = (4 * area) / (pi * major_axis_length ** 2)
    else:
        roundness = 0.0

    # 7. Compacidade (Compactness)
    # Compacidade = Perímetro^2 / Area
    # É o inverso da circularidade (com uma constante de escala)
    if area > 0:
        compactness = (perimeter ** 2) / area
    else:
        compactness = 0.0

    # 8. Perímetro/Área
    if area > 0:
        perimeter_area_ratio = perimeter / area
    else:
        perimeter_area_ratio = 0.0

    # 8. Número de Cantos (usando o algoritmo de Harris, que é mais complexo
    # e geralmente aplicado à imagem original, não à região. Para a região,
    # é mais comum usar aproximação de polígono, mas vamos focar nos descritores
    # de região do regionprops por simplicidade e robustez inicial.)
    # Para o número de cantos, seria necessário um passo adicional, mas
    # o regionprops não o fornece diretamente. Vamos omitir por enquanto
    # para manter o foco nos descritores de forma mais comuns.

    descriptors = {
        "Area": np.round(area, 2),
        "Perimetro": np.round(perimeter, 2),
        "Excentricidade": np.round(excentricity, 2),
        "Circularidade": np.round(circularity, 2),
        "Solidez": np.round(solidity, 2),
        "Alongamento": np.round(elongation, 2),
        "Redondeza": np.round(roundness, 2),
        "Compacidade": np.round(compactness, 2),
        # "Perimetro_Area_Ratio": perimeter_area_ratio,
        # "Orientacao_Graus": np.rad2deg(region.orientation) # Orientação em graus
    }

    return descriptors

def apply_transformations(image):
    """
    Aplica as transformações solicitadas (Rotação e Escala) à imagem.
    Retorna um dicionário de imagens transformadas.
    """
    transformed_images = {}

    # Rotações
    rotations = [45, 90, 180]
    for angle in rotations:
        # Rotação sem cortar a imagem (resize=True) e preenchendo com zeros (mode='constant')
        rotated_image = transform.rotate(image, angle, resize=True, mode='constant', cval=0)
        transformed_images[f"Rotacao_{angle}"] = rotated_image

    # Escala (Redução para 50%)
    scale_factor = 0.5
    # A função rescale usa anti-aliasing para melhor qualidade.
    # É necessário converter a imagem para float para evitar o erro "anti_aliasing must be False for boolean images"
    # que pode ocorrer se a imagem for carregada como booleana ou uint8 e o rescale tentar converter.
    image_float = image.astype(float)
    scaled_image = transform.rescale(image_float, scale_factor, anti_aliasing=True, channel_axis=-1)
    transformed_images["Escala_50"] = scaled_image

    return transformed_images

def process_image(image):
    """
    Pré-processa e extrai descritores de forma de uma imagem (array numpy).
    """
    try:
        # 1. Converter para escala de cinza
        if image.ndim == 3:
            # Verifica se a imagem tem 4 canais (RGBA) e converte para RGB se necessário
            if image.shape[-1] == 4:
                image = color.rgba2rgb(image)
            gray_image = color.rgb2gray(image)
        else:
            gray_image = image

        # 2. Binarização (usando limiar de Otsu)
        # O limiar de Otsu é um bom ponto de partida para binarização automática
        thresh = filters.threshold_otsu(gray_image)
        # Assumimos que o objeto é mais claro que o fundo (gray_image > thresh)
        binary = gray_image > thresh

        # 3. Rotulagem (Labeling) para identificar objetos/regiões
        # Converte a imagem binária para o tipo uint8 para evitar RuntimeWarnings
        labeled_image = measure.label(binary.astype(np.uint8))

        # 4. Extrair propriedades da região (Region Properties)
        regions = measure.regionprops(labeled_image)

        if not regions:
            # Tenta inverter a binarização se nenhum objeto for encontrado
            binary_inverted = gray_image < thresh
            # Converte a imagem binária invertida para o tipo uint8 para evitar RuntimeWarnings
            labeled_image_inverted = measure.label(binary_inverted.astype(np.uint8))
            regions = measure.regionprops(labeled_image_inverted)

            if not regions:
                # print("    -> Aviso: Nenhuma forma detectada após binarização e inversão.")
                return None

        # Processa apenas a maior região (o objeto principal)
        main_region = max(regions, key=lambda r: r.area)

        # 5. Calcular descritores de forma
        descriptors = calculate_shape_descriptors(main_region)

        return descriptors

    except Exception as e:
        # print(f"    -> Erro ao processar a imagem: {e}")
        return None

def process_image_file(file_path):
    """
    Carrega a imagem do arquivo e extrai os descritores.
    """
    try:
        image = io.imread(file_path)
        return process_image(image)
    except Exception as e:
        # print(f"    -> Erro ao carregar a imagem: {e}")
        return None

def calculate_distances(Vbase, Vtrans):
    """
    Calcula a Distância Euclidiana (Dt_i) e a Distância Média (D̄t)
    entre os vetores de descritores Vbase e Vtrans.
    """

    # 1. Preparar os dados
    # Converte os dicionários para DataFrames
    df_vbase = pd.DataFrame.from_dict(Vbase, orient='index')
    df_vtrans = pd.DataFrame.from_dict(Vtrans, orient='index')

    # Garante que as colunas (descritores) estejam na mesma ordem
    descriptors = df_vbase.columns.tolist()

  

    # 2. Calcular Dt_i (Distância Euclidiana para cada forma e transformação)

    # Dicionário para armazenar as distâncias por transformação
    distances_by_transformation = {}

    # Lista de transformações
    transformations = ["Rotacao_45", "Rotacao_90", "Rotacao_180", "Escala_50"]

    # Itera sobre cada imagem base
    for base_path, vbase_vector in df_vbase.iterrows():

        for t_name in transformations:
            # Constrói a chave esperada no Vtrans
            vtrans_key = f"{base_path}_{t_name}"

            if vtrans_key in df_vtrans.index:
                vtrans_vector = df_vtrans.loc[vtrans_key]

                # Garante que os vetores tenham a mesma ordem de descritores
                vbase_array = vbase_vector[descriptors].values
                vtrans_array = vtrans_vector[descriptors].values

                # Calcula a Distância Euclidiana (Dt_i)
                dt_i = np.linalg.norm(vtrans_array - vbase_array)

                # Armazena a distância
                if t_name not in distances_by_transformation:
                    distances_by_transformation[t_name] = []

                distances_by_transformation[t_name].append(dt_i)

    # 3. Calcular D̄t (Distância Média)

    mean_distances = {}

    print("\n--- Distâncias Médias (D̄t) ---")
    for t_name, distances in distances_by_transformation.items():
        # A fórmula D̄t = (1/99) * Sum(Dt_i) será calculada como a média simples
        # do número de formas que foram processadas com sucesso.
        mean_distance = np.mean(distances)
        mean_distances[t_name] = mean_distance
        print(f"D̄t ({t_name}): {mean_distance:.6f} (Baseado em {len(distances)} formas)")

    return distances_by_transformation, mean_distances

def iterate_images_and_extract_descriptors(directory_path):
    """
    Percorre recursivamente um diretório, identifica arquivos de imagem
    e extrai os descritores de forma.
    """
    print(f"Iniciando a extração de descritores no diretório: {directory_path}")

    if not os.path.exists(directory_path):
        print(f"Erro: O diretório '{directory_path}' não foi encontrado.")
        return

    # Usaremos um dicionário para armazenar os descritores, que será o nosso "Vbase"
    # Usaremos um dicionário para armazenar os descritores base
    Vbase = {}
    # Usaremos um dicionário para armazenar os descritores transformados
    Vtrans = {}

    # Percorre o diretório e seus subdiretórios
    for root, _, files in os.walk(directory_path):
        for file in files:
            file_path = os.path.join(root, file)

            if file.lower().endswith(IMAGE_EXTENSIONS):
                # print(f"\nProcessando: {file_path}")

                try:
                    # 1. Carrega a imagem original
                    original_image = io.imread(file_path)

                    # 2. Calcula Vbase
                    descriptors_base = process_image(original_image)

                    if descriptors_base:
                        Vbase[file_path] = descriptors_base
                        # print("    -> Descritores Vbase Extraídos.")

                        # 3. Aplica as transformações
                        transformed_images = apply_transformations(original_image)

                        # 4. Calcula Vtrans para cada transformação
                        for name, t_image in transformed_images.items():
                            descriptors_trans = process_image(t_image)

                            if descriptors_trans:
                                # A chave no Vtrans será o caminho do arquivo + nome da transformação
                                key = f"{file_path}_{name}"
                                Vtrans[key] = descriptors_trans
                                # print(f"    -> Descritores Vtrans ({name}) Extraídos.")
                            else:
                                print(f"    -> Aviso: Não foi possível extrair descritores para a transformação {name}.")
                    else:
                        print("    -> Aviso: Não foi possível extrair descritores Vbase.")

                except Exception as e:
                    print(f"    -> Erro geral ao processar o arquivo {file_path}: {e}")

    print("\n--- Resumo da Extração ---")
    print(f"Total de imagens Vbase processadas: {len(Vbase)}")
    print(f"Total de imagens Vtrans processadas: {len(Vtrans)}")

    # --- SALVANDO O Vbase E Vtrans EM ARQUIVOS CSV ---
        

    # Salva Vbase
    df_vbase = pd.DataFrame.from_dict(Vbase, orient='index')
    df_vbase.index.name = 'File_Path'
    df_vbase.to_csv("Vbase_shape_descriptors.csv")
    print("\nSucesso: Os 'Valores Base' (Vbase) foram salvos em 'Vbase_shape_descriptors.csv'")

    # Salva Vtrans
    df_vtrans = pd.DataFrame.from_dict(Vtrans, orient='index')
    df_vtrans.index.name = 'File_Path_Transformation'
    df_vtrans.to_csv("Vtrans_shape_descriptors.csv")
    print("Sucesso: Os 'Valores Transformados' (Vtrans) foram salvos em 'Vtrans_shape_descriptors.csv'")



    return Vbase, Vtrans # Retorna ambos os dicionários para uso posterior no notebook

if __name__ == "__main__":
    Vbase, Vtrans = iterate_images_and_extract_descriptors(base_path)

    # 5. Calcular as distâncias
    if Vbase and Vtrans:
        distances_by_transformation, mean_distances = calculate_distances(Vbase, Vtrans)
