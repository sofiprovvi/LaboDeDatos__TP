## 2DO TRABAJO PRÁCTICO LABORATORIO DE DATOS 
## GRUPO:Siu Guarani
## INTEGRANTES: Diego Eitan Aleman, Bruno Hoyo Correa, Sofía Provvisionato 
## 

#%%
## importamos las librerias

import pandas as pd
import duckdb as dd
import matplotlib.pyplot as plt
import seaborn as sb
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, precision_score,recall_score,accuracy_score
from sklearn.model_selection import train_test_split, KFold
from sklearn.tree import DecisionTreeClassifier, plot_tree
#%%
## cargamos el dataset
carpeta = ""
fashion = pd.read_csv(carpeta + "Fashion-MNIST.csv")
fashion = fashion[fashion.columns[1:786]]
df_pixel = fashion[fashion.columns[0:784]]
#%%_____________________________________________________________________ ANÁLISIS EXPLORATORIO _______________________________
#_______________________________________________________________________ ANÁLISIS EXPLORATORIO _______________________________
#_______________________________________________________________________ ANÁLISIS EXPLORATORIO _______________________________
#_______________________________________________________________________ ANÁLISIS EXPLORATORIO _______________________________


##creamos datasets auxiliares para cada una de las clases:

df0 = fashion[fashion['label'] == 0]
df0 = df0[df0.columns[0:784]]
df1 = fashion[fashion['label'] == 1]
df1 = df1[df1.columns[0:784]]
df2 = fashion[fashion['label'] == 2]
df2 = df2[df2.columns[0:784]]
df3 = fashion[fashion['label'] == 3]
df3 = df3[df3.columns[0:784]]
df4 = fashion[fashion['label'] == 4]
df4 = df4[df4.columns[0:784]]
df5 = fashion[fashion['label'] == 5]
df5 = df5[df5.columns[0:784]]
df6 = fashion[fashion['label'] == 6]
df6 = df6[df6.columns[0:784]]
df7 = fashion[fashion['label'] == 7]
df7 = df7[df7.columns[0:784]]
df8 = fashion[fashion['label'] == 8]
df8 = df8[df8.columns[0:784]]
df9 = fashion[fashion['label'] == 9]   
df9 = df9[ df9.columns[0:784]]

## contamos cuántas imágenes hay en cada clase:
conteo_clases = fashion['label'].value_counts()
## graficamos la cantidad de imágenes por clase:
plt.figure(figsize=(8, 5))
plt.bar(conteo_clases.index, conteo_clases.values, color='lightgreen', edgecolor='black')
plt.xlabel('Clase (Etiqueta)')
plt.ylabel('Cantidad de imágenes')
plt.title('Distribución de clases en Fashion-MNIST')
plt.xticks(conteo_clases.index)
plt.grid(axis='y', alpha=0.6)
plt.tight_layout()
plt.show()


#%%
## hacemos la imagen promedio de todas las clases:
img = fashion.drop('label', axis=1).mean().values.reshape(28, 28)
plt.imshow(img, cmap='gray')
plt.title('Imagen promedio ')
plt.colorbar()
plt.axis('off')
plt.show()

#%%
## calculamos la varianza de los pixeles:
X = df_pixel.values
media = np.mean(X, axis=0)
varianza = np.mean((X - media) ** 2, axis=0)
# graficamos la varianza por pixel: 
var = varianza.reshape(28, 28)
plt.imshow(var, cmap='hot')
plt.title('Varianza por píxel')
plt.colorbar()
plt.axis('off')
plt.show()


#%%
## creamos la funcion que crea la imagen promedio para modularizar el código:
def imgprom(x):
    ## agarra la clase
    clase = fashion[fashion['label'] == x]
    clase_avg_aux = []

    for i in clase:
        clase_avg_aux.append(clase[i].mean())

    clase_avg = pd.DataFrame(clase_avg_aux)
    clase_avg.drop(784,axis=0, inplace=True)


    return clase_avg

#%%
##creamos la imagen promedio para cada clase
Clases= [0,1,2,3,4,5,6,7,8,9]

for x in Clases:  
    img = imgprom(x).values.reshape(28, 28)
    plt.imshow(img, cmap='Greens')
    plt.title(f'Imagen promedio por clase {x}')
    plt.axis('off')
    plt.show()

## y las graficamos

#%%
# mostramos las diferencias entre las clases (1 y 2) y (2 y 6)

clase1prom = imgprom(1).values.reshape(28, 28)
clase2prom= imgprom(2).values.reshape(28, 28)
clase6prom = imgprom(6).values.reshape(28, 28)

plt.imshow(clase2prom - clase1prom, cmap='PiYG')
plt.title("Diferencia promedio clase 2 vs 1")
plt.colorbar()
plt.axis('off')
plt.show()

plt.imshow(clase2prom - clase6prom, cmap='PiYG')
plt.title("Diferencia promedio clase 2 vs 6")
plt.colorbar()
plt.axis('off')
plt.show()
#%%
# agarramos imagenes que sean de la clase 8

imagenes = df8.values
muestra = imagenes[:9]

## ponemos las 9 primeras para ver algunos ejemplos
fig, axs = plt.subplots(3, 3, figsize=(6, 6))

for i in range(3):
    for j in range(3):
        idx = i * 3 + j
        axs[i, j].imshow(muestra[idx].reshape(28, 28), cmap='Greens')
        axs[i, j].axis('off')
## y luego las ponemos en una imagen de 3x3
plt.suptitle("Ejemplos de imágenes de la clase 8", fontsize=14)
plt.tight_layout()
plt.show()
#%%
## hacemos algo parecido a lo que hicimos con todas las clases pero 
## ahora para la clase 8

X8 = df8.values
media8 = np.mean(X8, axis=0)
varianza8 = np.mean((X8 - media8) ** 2, axis=0)

# mostramos la varianza en la 8 
var8 = varianza8.reshape(28, 28)

plt.imshow(var8, cmap='hot')
plt.title('Varianza por píxel en la clase 8')
plt.colorbar()
plt.axis('off')
plt.show()





#%%_________________________________________________ CLASIFICACIÓN BINARIA _______________________________
#___________________________________________________ CLASIFICACIÓN BINARIA _______________________________
#___________________________________________________ CLASIFICACIÓN BINARIA _______________________________
#___________________________________________________ CLASIFICACIÓN BINARIA _______________________________




#creamos un df con los datos de las clases 0 y 8
consulta =  """
SELECT * FROM fashion WHERE label == 0 OR label == 8
"""
fashion2 = dd.sql(consulta).df()
fashion2_aux = fashion2[fashion2.columns[0:784]]

"""
Como ya habíamos probado antes para todas las clases, hay la misma cantidad de imágenes por cada clase.
Por lo tanto, con las clases 0 y 8 no hay excepción. De igual manera, para mostrar que 
este subconjunto de imágenes con clases de 0 y 8 está balanceado, graficamos la cantidad
de imágenes en el dataframe de estas dos clases.
"""
conteo_clases_0y8 = fashion2['label'].value_counts()
print(conteo_clases_0y8)

plt.bar(conteo_clases_0y8.index.astype(str), conteo_clases_0y8.values, color='skyblue', edgecolor='black')
plt.title("Distribución de las clases 0 y 8")
plt.xlabel("Clase")
plt.ylabel("Cantidad de imágenes")
plt.grid(axis='y')
plt.show()

#%%

#Vamos a buscar los pixeles que se usan solo en una de las 2 clases:

#Calculamos la imagen promedio de la clase 0:
avg0_aux = []
for i in df0:
    avg0_aux.append(df0[i].mean())
avg0 = pd.DataFrame(avg0_aux)

#Calculamos la imagen promedio de la clase 8:
avg8_aux = []
for i in df8:
    avg8_aux.append(df8[i].mean())
avg8 = pd.DataFrame(avg8_aux)

#ploteamos la diferecnia
DIFERENCIA = avg0 - avg8
img = np.array(DIFERENCIA).reshape((28,28))
plt.imshow(img, cmap='PiYG')
plt.title('Diferencia de uso de pixeles entre clases 0 y 8')
plt.colorbar()
plt.axis('off')
plt.show()

DIFERENCIA = DIFERENCIA.abs()

#%%
#seleccionamos los pixeles donde la diferencia es mas grande
pixeles = []
for i in range(0,30):
    pixeles.append(DIFERENCIA.idxmax())
    DIFERENCIA = DIFERENCIA.drop(pixeles[i])
    pixeles[i] = 'pixel' + str(pixeles[i].iloc[0])

#%%
## Vamos a hacer los gráficos tomando 1,5 y 10 pixeles como parámetros
## y tomando Ks en el rango [1,101] salteando de 5 en 5 para evitar un costo de computación tan alto 
## pero sin perder demasiada precisión a la hora de buscar un k adecuado.

#definimos los df sobre los que vamos a clasificar:
X = fashion2[pixeles]
y = fashion2['label']

# división en train y test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=1)

#evaluamos para los k
valores_k = list(range(1,31))

#Función para modularizar el código en el que hay que repetir varias veces los gráficos 
def grafico_re_largo(pix,i):
    
    resultados = []
    
    #elegimos solo los pixeles que vamos a usar en cada ciclo:
    X_train_ = X_train.iloc[:,i*pix:i*pix+pix]
    X_test_ = X_test.iloc[:,i*pix:i*pix+pix]
    y_train_ = y_train
    y_test_ = y_test
    
    #mostramos los pixeles que usamos:
    datos = np.zeros(784)
    for n in range(0,pix):
        datos[int(pixeles[i+n+n][5:])] = 1
    datos = datos.reshape(28, 28)
    
    plt.imshow(datos, cmap='Greens')
    plt.title('Pixeles usados como parametro')
    plt.colorbar()
    plt.axis('off')
    plt.show()
    
    
    #clasificamos con knn:
    for k in valores_k:
        modelo = KNeighborsClassifier(n_neighbors=k)
        modelo.fit(X_train_, y_train_)
    
        y_pred_train = modelo.predict(X_train_)
        y_pred_test = modelo.predict(X_test_)
        
    ## usamos las métricas de exhaustividad y precisión:
        resultados.append({
            'k': k,
            'Train_recall': recall_score(y_train_, y_pred_train, average='binary', pos_label=0),
            'Test_recall': recall_score(y_test_, y_pred_test, average='binary', pos_label=0),
            'Train_precision': precision_score(y_train_, y_pred_train, average='binary', pos_label=0),
            'Test_precision': precision_score(y_test_, y_pred_test, average='binary', pos_label=0), })
        
        compendio_xxl.append([resultados[len(resultados)-1]['Test_recall'],resultados[len(resultados)-1]['Test_precision']])
        
   
    
    df_resultados = pd.DataFrame(resultados)
    
    
    ## vamos a graficar la exhaustividad del modelo en funcion de k---------------------------------------
    plt.figure(figsize=(8, 5))
    plt.plot(valores_k, df_resultados['Train_recall'], marker='o', label='Train',markersize=8)
    plt.plot(valores_k, df_resultados['Test_recall'], marker='o', label='Test',markersize=8)
    
    ##  para sumarle al grafico buscamos cual es el mejor test:
    maximo = df_resultados['Test_recall'].idxmax()
    k_maximo = valores_k[maximo]
    r_max = df_resultados['Test_recall'][maximo]
    recall.append([k_maximo,df_resultados['Test_recall'].max()])
    
    ## marcamos especialmente estos dos puntos:
    plt.plot(k_maximo, r_max, marker='o', color='green', markersize=12, label=f'Mejor Test (k={k_maximo})')
    ##
    plt.xlabel('Número de vecinos (k)')
    plt.ylabel('Recall')
    plt.title(f'Exhaustividad en función de k tomando {pix} parametros (grupo {i+1})')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    
    
    ## vamos a graficar la precision del modelo en funcion de k------------------------------------------
    plt.figure(figsize=(8, 5))
    plt.plot(valores_k, df_resultados['Train_precision'], marker='o', label='Train',markersize=8)
    plt.plot(valores_k, df_resultados['Test_precision'], marker='o', label='Test',markersize=8)
    
    ##  para sumarle al grafico buscamos cual es el mejor test:
    maximo = df_resultados['Test_precision'].idxmax()
    k_maximo = valores_k[maximo]
    p_max = df_resultados['Test_precision'][maximo]
    precision.append([k_maximo,df_resultados['Test_precision'].max()])
    
    ## marcamos especialmente estos dos puntos:
    plt.plot(k_maximo, p_max, marker='o', color='green', markersize=12, label=f'Mejor Test (k={k_maximo})')
    ##
    plt.xlabel('Número de vecinos (k)')
    plt.ylabel('Recall')
    plt.title(f'Precision en función de k tomando {pix} parametros (grupo {i+1})')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    


## graficamos para las diferentes cantidades de parámetros:


compendio_xxl = []

for pix in [1,3,5,7,10]:#seleccionamos la cantidad de pixeles a evaluar en cada ciclo:

    recall = []  
    precision = [] 
    
    for i in range(0,2):#calculamos para los dos grupos de pixeles:
        grafico_re_largo(pix,i)
        
    mejor_subgrupo_r = 1#varaible para poder decir qué subgrupo fue mejor:
    for i in range(len(recall)):
        if recall[i][1]>recall[0][1]:
            recall[0]= recall[i]
            mejor_subgrupo_r += 1
            
    print(f"la mejor exhaustividad que se obtiene con {pix} pixel/es como parametro/s es de {np.round(recall[0][1],5)} tomando el grupo de pixeles Nro {mejor_subgrupo_r} y con k = {recall[0][0]}")
            
    mejor_subgrupo_p = 1 #variable para poder decir qué subgrupo fue mejor:
    for i in range(len(precision)):
        if precision[i][1]>precision[0][1]:
            precision[0]= precision[i]
            mejor_subgrupo_p += 1
            
    print(f"la mejor precisión que se obtiene con {pix} pixel/es como parametro/s es de {np.round(precision[0][1],5)} tomando el grupo de pixeles Nro {mejor_subgrupo_p} y con k = {precision[0][0]}")
    
    print('\n')

#%%
promedio_xxl_r = []
for i in range(0,30):
    for x in range(0,len(compendio_xxl)-1,30):
        aux = []
        aux.append(compendio_xxl[x+i][0])
    promedio_xxl_r.append(np.mean(aux))
    
df_r = pd.DataFrame(promedio_xxl_r)   
    
promedio_xxl_p = []
for i in range(0,30):
    for x in range(0,len(compendio_xxl)-1,30):
        aux = []
        aux.append(compendio_xxl[x+i][1])
    promedio_xxl_p.append(np.mean(aux))

df_p = pd.DataFrame(promedio_xxl_p)   


plt.figure(figsize=(8, 5))
plt.plot(valores_k, df_p, marker='o', label='Promedio de precision',markersize=8)
plt.plot(valores_k, df_r, marker='o', label='Promedio de recall',markersize=8)
plt.xlabel('Número de vecinos (k)')
plt.ylabel('%')
plt.title('Promedio de precision y recall segun k')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
#%%__________________________________________________________________________________________
#____________________________________________________________________________________________
#___________________________________ CLASIFICACIÓN MULTICLASE _______________________________
#____________________________________________________________________________________________

#función por si quiero ver el árbol:
def ver_arbol(X,Y,criterio,depth):  
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.25, random_state=1)
    arbol = DecisionTreeClassifier(criterion=criterio,max_depth=depth)
    arbol.fit(X_train, Y_train) #o test
    plt.figure(figsize=[20,10])
    plot_tree(arbol,feature_names = [str(i) for i in range(X_train.shape[1])],class_names=['0','1','2','3','4','5','6','7','8','9','10'],filled=True,rounded=True,fontsize=8) 
    plt.show()
#%%
#3)
##a) Separamos en datos de desarrollo (DEV) y held-out:
X = df_pixel
Y = fashion['label']
XDEV, Xheldout, YDEV, Yheldout = train_test_split(X,Y, test_size=0.2, random_state=1)
#%%
##b) Ajustamos el modelo de árbol de decisión con los DEV. Probamos con distintas profundidades (entre 1 y 10):
def ajustar_arbol(Xdev,Ydev,criterio):
    #Separamos los datos para train y test:
    Xdev_train, Xdev_test, Ydev_train, Ydev_test = train_test_split(Xdev, Ydev, test_size=0.2, random_state=1)
    
    #Definimos las profundidades con las que vamos a probar construir los árboles:
    profundidades = list(range(1,11,2))
    resultados = []
    
    for d in profundidades:
            arbol = DecisionTreeClassifier(criterion = criterio, max_depth= d)
            arbol = arbol.fit(Xdev_train, Ydev_train)
            Ydev_pred_train = arbol.predict(Xdev_train)
            Ydev_pred_test = arbol.predict(Xdev_test)

    ##Calculamos la exactitud en train y test de cada árbol y la almacenamos junto con su profundidad:
            resultados.append({
             'depth': d,
             'Train_Accuracy': accuracy_score(Ydev_train, Ydev_pred_train),
             'Test_Accuracy': accuracy_score(Ydev_test, Ydev_pred_test)
             })
    
    #Construímos un DataFrame con los datos compilados:
    df_resultados = pd.DataFrame(resultados)
    
    ##Graficamos la exactitud del modelo en función de la profundidad:
    plt.figure(figsize=(8, 5))
    plt.plot(profundidades,df_resultados['Train_Accuracy'], marker='o', color='orange', label='Train',markersize=8)
    plt.plot(profundidades,df_resultados['Test_Accuracy'], marker='o', color='blue',label='Test',markersize=8)
    
    ##Para sumarle al gráfico, buscamos cuál es el mejor test:
    maximo = df_resultados['Test_Accuracy'].idxmax()
    depth_maximo = df_resultados['depth'][maximo]
    acc_max = df_resultados['Test_Accuracy'][maximo]
    ## y marcamos especialmente ese punto:
    plt.plot(depth_maximo, acc_max, marker='o', color='green', markersize=12, label=f'Mejor Test (p={depth_maximo}')
    #Ploteamos:
    plt.xlabel('Profundidad')
    plt.ylabel('Accuracy')
    plt.title(f'Exactitud en función de la profundidad (criterio={criterio})')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    
    #Entrenamos, con todo el DEV, al mejor modelo con la profundidad que mejor funcionó:
    arbol_final = DecisionTreeClassifier(max_depth=depth_maximo)
    arbol_final.fit(Xdev, Ydev)
    
ajustar_arbol(XDEV,YDEV,'gini')
#%%
"""
#c) Comparamos y seleccionamos distintos árboles
de decisión, con distintos hiperparámetos, con profundidades entre 1 y 10,
utilizando validación cruzada con k-folding. ¿Cuál fue el mejor
modelo? Documentamos con un gráfico cuál configuración de hiperparámetros es la
mejor, y qué performance tiene.
"""

def ajustar_mejor_arbol(Xdev,Ydev,Xh,Yh):
    profundidades = list(range(1,11,2)) #Asignamos las depths con las que vamos a experimentar
    criterios = ['entropy',	'gini'] #Asignamos los criterios de elección de atributos con los que vamos a experimentar
    kf = KFold(n_splits=5) #Asignamos cuántos folds queremos hacer.
    scores_promedio=np.array([]) #Lista que va a compilar la accuracy promedio de cada árbol
    info=[] #Lista con la que vamos a generar un DataFrame con toda la información.
    
    for criterio in criterios:
      #Generamos una matriz por cada criterio.
      #Contiene una fila por cada fold y una columna por cada árbol:
      resultados = np.zeros((5, len(profundidades))) 
      
      #Hacemos K-folding:
      for i, (train_index, test_index) in enumerate(kf.split(Xdev)):

        kf_X_train, kf_X_test = Xdev.iloc[train_index], Xdev.iloc[test_index]
        kf_y_train, kf_y_test = Ydev.iloc[train_index], Ydev.iloc[test_index]
        
        for j, d in enumerate(profundidades):
            arbol = DecisionTreeClassifier(criterion=criterio,max_depth = d)
            arbol.fit(kf_X_train, kf_y_train)
            pred = arbol.predict(kf_X_test)
            score = accuracy_score(kf_y_test,pred)
            resultados[i, j] = score
        
        #Compilamos toda la información:
        info.append({
         'depth':profundidades[i],
         'criterio':criterio,
         'score':resultados[:,i].mean(axis=0) #accuracy promedio del árbol,
         })
      
      #Juntamos las accuracy promedio de todos los árboles:
      scores_promedio = np.concatenate((scores_promedio, resultados.mean(axis = 0))) 
    
    #Construímos el DataFrame con toda a información:
    df_info = pd.DataFrame(info)
    
    ##Graficamos la accuracy promedio del modelo en función de la profundidad:
    plt.figure(figsize=(8, 5))
    plt.plot(profundidades,scores_promedio[0:5], marker='o', color='blue',label='Test entropy',markersize=8)
    plt.plot(profundidades,scores_promedio[5:10], marker='o', color='red',label='Test gini',markersize=8)
    
    ##Para sumarle al gráfico, buscamos cuál fue el mejor test:
    maximo =  df_info['score'].idxmax()
    depth_maximo = df_info['depth'][maximo]
    acc_max = df_info['score'][maximo]
    crit_max = df_info['criterio'][maximo]
    ##y lo marcamos especialmente:
    plt.plot(depth_maximo, acc_max, marker='o', color='green', markersize=12, label=f'Mejor Test (p={depth_maximo},{crit_max})')
    #Ploteamos:
    plt.xlabel('Profundidad')
    plt.ylabel('Accuracy promedio')
    plt.title('Exactitud promedio (con K-folding) en función de la profundidad')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    
    #Entrenamos el modelo elegido a partir del inciso previo, ahora en todo el DEV:
    arbol_final = DecisionTreeClassifier(criterion=crit_max, max_depth=depth_maximo)
    arbol_final.fit(Xdev, Ydev)
    
    #d) Utilizamos el modelo para predecir las clases en el conjunto held-out
    #y reportamos la performance:
    Yhpred = arbol.predict(Xh)
    performance = accuracy_score(Yh,Yhpred)
    print(f'El modelo elegido, con depth={depth_maximo},criterio={crit_max}, a la hora de predecir las clases del conjunto held-out tiene una exactitud de {performance}')
    return arbol_final

arbol_final = ajustar_mejor_arbol(XDEV, YDEV, Xheldout, Yheldout)
#%%
#Calculamos algunas matrices de confusión para ver los errores entre clases:
def matriz_confusion(arbol,Xh,Yh,a,b):
    Yhpred = arbol.predict(Xh)
    matriz_test = confusion_matrix(Yh, Yhpred, labels=[a, b])
    # mostramos la de train
    sb.heatmap(matriz_test, 
            annot=True, cmap='Blues',
            fmt='g', 
            xticklabels=[a, b],
            yticklabels=[a, b])
    plt.imshow(matriz_test, cmap='Blues')
    plt.title(f'Matriz de confusión entre clases {a} y {b} - Evaluación conjunto held-out')
    plt.xticks([0, 1], labels=[a, b])
    plt.yticks([0, 1], labels=[a, b])
    plt.xlabel("Predicción")
    plt.ylabel("Valor real")
    plt.show()

matriz_confusion(arbol_final,Xheldout,Yheldout,5,7)
matriz_confusion(arbol_final,Xheldout,Yheldout,0,8)
matriz_confusion(arbol_final,Xheldout,Yheldout,2,6)
matriz_confusion(arbol_final,Xheldout,Yheldout,4,6)



def matriz_confusion_tot(arbol,Xh,Yh):
    Yhpred = arbol.predict(Xh)
    matriz_test = confusion_matrix(Yh, Yhpred, labels=[0,1,2,3,4,5,6,7,8,9])
    sb.heatmap(matriz_test, 
            annot=True, cmap='Blues',
            fmt='g', 
            xticklabels=[0,1,2,3,4,5,6,7,8,9],
            yticklabels=[0,1,2,3,4,5,6,7,8,9])
    plt.imshow(matriz_test, cmap='Blues')
    plt.title('Matriz de confusión entre clases - Evaluación conjunto held-out')
    plt.xticks([0,1,2,3,4,5,6,7,8,9], labels=[0,1,2,3,4,5,6,7,8,9])
    plt.yticks([0,1,2,3,4,5,6,7,8,9], labels=[0,1,2,3,4,5,6,7,8,9])
    plt.xlabel("Predicción")
    plt.ylabel("Valor real")
    plt.show()
    
matriz_confusion_tot(arbol_final,Xheldout,Yheldout)








