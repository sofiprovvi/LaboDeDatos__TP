## TRABAJO PRÁCTICO LABO DE DATOS 1-01
## GRUPO:Siu Guarani
## INTEGRANTES: Diego Eitan Aleman, Bruno Hoyo Correa, Sofía Provvisionato 
## 

#-------------------------------------------------------------------
#-------------------------------------------------------------------
#-----------------------IMPORTACIÓN DE LIBRERIAS--------------------
#-------------------------------------------------------------------
#-------------------------------------------------------------------


# Importamos bibliotecas:
import pandas as pd
import duckdb as dd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

#%%
#-------------------------------------------------------------------
#-------------------------------------------------------------------
#-----------------------IMPORTACIÓN DE DATOS -----------------------
#-------------------------------------------------------------------
#-------------------------------------------------------------------

# Importamos los datasets que vamos a utilizar en este programa:
# Estos son los archivos originales que luego modificaremos para que se
# adepten a nuestra normalizacion.
    

carpeta=""

bibliotecas_populares = pd.read_csv(carpeta +"bibliotecas-populares.csv")
establecimientos_educativos = pd.read_excel(carpeta +"2022_padron_oficial_establecimientos_educativos.xlsx")
padron_poblacion = pd.read_excel(carpeta + "padron_poblacion.xlsx")
bibliotecas_populares = bibliotecas_populares.astype({'id_departamento': 'float'})
#%%

#-------------------------------------------------------------------
#-------------------------------------------------------------------
#-----------------------INICIO LIMPIEZA DE DATOS--------------------
#-------------------------------------------------------------------
#-------------------------------------------------------------------

# Limpiamos los datos tal y como especificamos en nuestro DER:

"""--------------------------------------BIBLIOTECA--------------------------------------"""
"""--------------------------------------BIBLIOTECA--------------------------------------"""
"""--------------------------------------BIBLIOTECA--------------------------------------"""

#La base de BP toma a toda la ciudad como un único departamento,
#por lo que tenemos que buscar en qué comuna queda cada biblioteca que está ubicada en CABA
#para remplazar manualmente el dato

#creamos un diccionario con las direcciones y su correspondiente comuna:
direcciones_comuna = {
        'Pje.Nicolás Granada 1660':'Comuna 15',
        'Av.R.Balbín 4221 0':'Comuna 12',
        'Directorio 4623':'Comuna 9',
        'Santo Tomé 2496':'Comuna 11',
        'Antezana 340':'Comuna 15',
        'Azcuenaga 718 0':'Comuna 3',
        'Maza 755 1':'Comuna 5',
        'Baigorria 3373':'Comuna 11',
        'Avellaneda 542':'Comuna 6',
        'Bragado 5950 0':'Comuna 6',
        'Céspedes 3929':'Comuna 15',
        'Albarellos 2985':'Comuna 12',
        'Del Barco Centenera 1359':'Comuna 7',
        'Perón 1591':'Comuna 1',
        'Avda. Eva Perón 1800':'Comuna 7',
        'Gral.César Díaz 2453':'Comuna 11',
        'Güemes 4621/01 0':'Comuna 14',
        'Bolivia 4801 0':'Comuna 12',
        'Llerena 2727':'Comuna 15',
        'Lezica 3909 0':'Comuna 5',
        'La Facultad 1772 0':'Comuna 9',
        'Brandsen 805':'Comuna 4',
        'Junín 165':'Comuna 3',
        'Acevedo 666':'Comuna 14',
        'Bucarelli 2583':'Comuna 12',
        'García del Río 2735':'Comuna 12',
        'Andalgalá 2051':'Comuna 9',
        'P.Goyena 1579':'Comuna 6',
        'Gallardo 616':'Comuna 10',
        'Av.de la Riestra 5655':'Comuna 8',
        'Suárez 1301':'Comuna 4',
        'Martinez Castro y Pasaje D 0':'Comuna 8',
        'Carlos Calvo 1459':'Comuna 1',
        'Pieres 226':'Comuna 9',
        'San Pedrito 1026':'Comuna 7',
        'Perú 823':'Comuna 1',
        'Calle 2 de abril de 1982 6730':'Comuna 8',
        'Thompson esq. Valle 502':'Comuna 6',
        'Austria 2156':'Comuna 2',
        'Simbrón 3058':'Comuna 11',
        'Calle Arengreen 1187':'Comuna 6',
        'Av.La Plata 85':'Comuna 6',
        'Cockrane 2334':'Comuna 12'
    }

#y otro con las comunas y su correspondiente id:
comuna_id = {
    'Comuna 1':'2101',
    'Comuna 2':'2102',
    'Comuna 3':'2103',
    'Comuna 4':'2104',
    'Comuna 5':'2105',
    'Comuna 6':'2106',
    'Comuna 7':'2107',
    'Comuna 8':'2108',
    'Comuna 9':'2109',
    'Comuna 10':'2110',
    'Comuna 11':'2111',
    'Comuna 12':'2112',
    'Comuna 13':'2113',
    'Comuna 14':'2114',
    'Comuna 15':'2115'
    }

#cambiamos los nombres de deptos con problemas en el df original:
for x in direcciones_comuna:        
    bibliotecas_populares.loc[bibliotecas_populares['domicilio'] == x , 'departamento'] = direcciones_comuna[x]

#cambiamos los ids de depto con problemas en el df original:
for x in comuna_id:
    bibliotecas_populares.loc[bibliotecas_populares['departamento'] == x , 'id_departamento'] = comuna_id[x]
    
    
#con el df corregido, creamos la tabla que vamos a usar:

consultaSQL = """
              SELECT 
                      nro_conabip, 
                      nombre AS nombre_biblioteca,
                      id_departamento, 
                      mail, 
                      fecha_fundacion,
              FROM bibliotecas_populares
              """

Biblioteca = dd.sql(consultaSQL).df()

##Ahora modificamos la columna mail para que nos de el dominio
##(para luego en la consulta cuatro, donde se nos pide el dominio de mail
##mas utilizado)
mail = Biblioteca['mail'].str.split('@').str[1]
def armo_dominio():
    for i in range (0,1902):
        Biblioteca.iloc[i,3] = mail.iloc[i]
        
armo_dominio()        

#%%
"""--------------------------------------ESTABLECIMIENTO--------------------------------------"""
"""--------------------------------------ESTABLECIMIENTO--------------------------------------"""
"""--------------------------------------ESTABLECIMIENTO--------------------------------------"""

#Sacamos las primeras 5 filas porque no son parte de la tabla:
ee = establecimientos_educativos.iloc[6:63667]
#Asignamos los nombres de las columnas correctamente:
ee.columns = list(establecimientos_educativos.iloc[5])
ee = ee.astype({'Código de localidad': 'int'})
#Escribimos el cod_localidad como el id_departamento:
for i in range (0,63660):
    ee.iloc[i,9]= int(ee.iloc[i,9]/1000)

consultaSQL = """
              SELECT ee.Cueanexo, 
                     ee.Nombre AS nombre_establecimiento, 
                     ee."Código de localidad" AS id_departamento 
              FROM ee
              WHERE Común = '1'
              """
Establecimiento = dd.sql(consultaSQL).df()
#%%
"""--------------------------------------SE_CURSAN Y NIVELES--------------------------------------"""
"""--------------------------------------SE_CURSAN Y NIVELES--------------------------------------"""
"""--------------------------------------SE_CURSAN Y NIVELES--------------------------------------"""

#Dejamos hasta las columnas de modalidad común:
hasta_comun = ee[ee.columns[1:27]] 

consultaSQL = """
              SELECT t.Cueanexo, 
                  CASE WHEN (t."Nivel inicial - Jardín maternal" = '1' OR t."Nivel inicial - Jardín de infantes" = '1' )
                  THEN 'jardin'
                  ELSE ''
                  END AS Nivel
              
              FROM hasta_comun AS t
              WHERE t.Común = '1' AND 
              (t."Nivel inicial - Jardín maternal" = '1' OR t."Nivel inicial - Jardín de infantes" = '1' )
              """
jardin = dd.sql(consultaSQL).df() 

## hacemos la parte de jardin
consultaSQL = """
              SELECT t.Cueanexo, 
                  CASE WHEN (t.Primario = '1')
                  THEN 'primaria'
                  ELSE ''
                  END AS Nivel
              
              FROM hasta_comun AS t
              WHERE t.Común = '1' AND 
              (t.Primario = '1')
              """
primaria = dd.sql(consultaSQL).df() 
       
## hacemos la parte de primaria
consultaSQL = """
              SELECT t.Cueanexo, 
                  CASE WHEN (t.Secundario = '1' OR t."Secundario - INET" = '1' OR t.SNU = '1' OR t."SNU - INET" = '1')
                  THEN 'secundaria'
                  ELSE ''
                  END AS Nivel
              
              FROM hasta_comun AS t
              WHERE t.Común = '1' AND 
              (t.Secundario = '1' OR t."Secundario - INET" = '1' OR t.SNU = '1' OR t."SNU - INET" = '1')
              """
secundaria = dd.sql(consultaSQL).df() 
            
## Por último la de secundaria
consultaSQL = """
              SELECT * FROM jardin
              UNION
              SELECT * FROM primaria
              UNION
              SELECT * FROM secundaria
             
              """              
    
se_cursan = dd.sql(consultaSQL).df()

#Creamos la tabla que especifique cuáles son los niveles:
Niveles = {'Nivel':['jardin', 'primaria','secundaria']}
Niveles = pd.DataFrame(data=Niveles)
## para así obtener la tabla Nivel que es la unión de estas 3 anteriores 
         
#%%
"""--------------------------------------Provincia--------------------------------------"""
"""--------------------------------------Provincia--------------------------------------"""
"""--------------------------------------Provincia--------------------------------------"""

consultaSQL = """
              SELECT DISTINCT id_provincia, 
                              provincia AS nombre_provincia
              FROM bibliotecas_populares 
              """
Provincia = dd.sql(consultaSQL).df() 

Provincia = Provincia.astype({'id_provincia':'float'})
#%%
"""--------------------------------------POBLACIÓN--------------------------------------"""
"""--------------------------------------POBLACIÓN--------------------------------------"""
"""--------------------------------------POBLACIÓN--------------------------------------"""

#Sacamos las primeras 12 filas porque no son parte de la tabla:
padron_poblacion.iloc[14,0]='nombre_depto'
padron_poblacion.iloc[14,3]='id_departamento'
Poblacion = padron_poblacion.iloc[12:56596]
#Asignamos los nombres de las columnas correctamente:
Poblacion.columns = list(padron_poblacion.iloc[14])
Poblacion = Poblacion[Poblacion.columns[0:4]] 

#Quitamos todas las filas que no representen los Casos o Edades:
consultaSQL = """
            SELECT Casos
            FROM Poblacion
            WHERE Edad LIKE 'AREA%' 
            """
deptos = dd.sql(consultaSQL).df()  

consultaSQL = """
            SELECT REPLACE(Edad, 'AREA # ','') AS id_departamento
            FROM Poblacion
            WHERE Edad LIKE 'AREA%' 
            """
areas = dd.sql(consultaSQL).df()  

## 
consultaSQL = """
            SELECT  nombre_depto, Edad AS grupo_etario,Casos,id_departamento
            FROM Poblacion
            WHERE Edad != 'Total' AND 
                  Edad NOT LIKE 'AREA%' AND
                  Edad NOT LIKE 'RESUMEN%' AND 
                  Edad != 'Edad'
            """
           
Poblacion = dd.sql(consultaSQL).df() 

#Convertimos todos los datos numéricos a float:
Poblacion = Poblacion.astype({'Casos': 'float'})
Poblacion = Poblacion.astype({'grupo_etario': 'float'})
Poblacion = Poblacion.astype({'nombre_depto': 'str'})
Poblacion = Poblacion.astype({'id_departamento': 'str'})

def asigno(p,x,pos):
    n=-1
    edad=1
    i=0
    while i<(53949) and n<527:
       if p.iloc[i,edad]>0:
          p.iloc[i,pos]=x.iloc[n,0]
       else: 
          n+=1
          p.iloc[i,pos]=x.iloc[n,0]
       i+=1 
         
asigno(Poblacion,areas,3) #asignamos id_departamento
asigno(Poblacion,deptos,0) #asignamos nombre_depto

Poblacion.loc[Poblacion['nombre_depto'] == 'Comuna 1', 'id_departamento'] = '2101'
Poblacion.loc[Poblacion['nombre_depto'] == 'Comuna 2', 'id_departamento'] = '2102'
Poblacion.loc[Poblacion['nombre_depto'] == 'Comuna 3', 'id_departamento'] = '2103'
Poblacion.loc[Poblacion['nombre_depto'] == 'Comuna 4', 'id_departamento'] = '2104'
Poblacion.loc[Poblacion['nombre_depto'] == 'Comuna 5', 'id_departamento'] = '2105'
Poblacion.loc[Poblacion['nombre_depto'] == 'Comuna 6', 'id_departamento'] = '2106'
Poblacion.loc[Poblacion['nombre_depto'] == 'Comuna 7', 'id_departamento'] = '2107'
Poblacion.loc[Poblacion['nombre_depto'] == 'Comuna 8', 'id_departamento'] = '2108'
Poblacion.loc[Poblacion['nombre_depto'] == 'Comuna 9', 'id_departamento'] = '2109'
Poblacion.loc[Poblacion['nombre_depto'] == 'Comuna 10', 'id_departamento'] = '2110'
Poblacion.loc[Poblacion['nombre_depto'] == 'Comuna 11', 'id_departamento'] = '2111'
Poblacion.loc[Poblacion['nombre_depto'] == 'Comuna 12', 'id_departamento'] = '2112'
Poblacion.loc[Poblacion['nombre_depto'] == 'Comuna 13', 'id_departamento'] = '2113'
Poblacion.loc[Poblacion['nombre_depto'] == 'Comuna 14', 'id_departamento'] = '2114'
Poblacion.loc[Poblacion['nombre_depto'] == 'Comuna 15', 'id_departamento'] = '2115'
Poblacion.loc[Poblacion['nombre_depto'] == 'Río Grande', 'id_departamento'] = '94007'
Poblacion.loc[Poblacion['nombre_depto'] == 'Ushuaia', 'id_departamento'] = '94014'
Poblacion.loc[Poblacion['nombre_depto'] == 'Tolhuin', 'id_departamento'] = '94011'


#%% 
"""--------------------------------------DEPARTAMENTO--------------------------------------"""
"""--------------------------------------DEPARTAMENTO-------------------------------------"""
"""--------------------------------------DEPARTAMENTO--------------------------------------"""


consultaSQL = """
              SELECT DISTINCT p.id_departamento,
                              p.nombre_depto,
                              p2.id_provincia,
                              ee.Jurisdicción AS provincia,
              FROM Poblacion AS p
              JOIN 
              ee ON p.id_departamento = ee."Código de localidad"
              JOIN Provincia AS p2
              ON
                  p2.nombre_provincia=ee.Jurisdicción
              """
Departamento = dd.sql(consultaSQL).df()


def agregamos(prov):
    prov_establecimientos = ee[ee['Jurisdicción'] == prov ]   
    
    prov_deptos = prov_establecimientos[['Código de localidad', 'Departamento']].drop_duplicates()
    
    prov_deptos = prov_deptos.rename(columns={
                                            'Código de localidad': 'id_departamento',
                                            'Departamento': 'nombre_depto'
    })
    prov_deptos['provincia'] = prov
    prov_deptos['id_departamento'] = prov_deptos['id_departamento'].astype(str)
    
    return prov_deptos    

comunas_caba = agregamos('Ciudad de Buenos Aires')
deptos_tdf= agregamos ('Tierra del Fuego')
    
Departamento = Departamento[Departamento['provincia'] != 'Ciudad de Buenos Aires' ]
Departamento = Departamento[Departamento['provincia'] != 'Tierra del Fuego' ]

Departamento = pd.concat([Departamento,comunas_caba])
Departamento= pd.concat([Departamento, deptos_tdf])

Departamento = Departamento.drop_duplicates(subset=['nombre_depto', 'provincia'], keep='first')
Departamento = Departamento.drop_duplicates(subset=['id_departamento'], keep='first')

Departamento.loc[Departamento['provincia'] == 'Ciudad de Buenos Aires', 'id_provincia'] = 2
Departamento.loc[Departamento['provincia'] == 'Tierra del Fuego', 'id_provincia'] = 94
Departamento = Departamento.astype({'id_provincia': 'float'})

#Sacamos las columnas innecesarias:
Departamento = Departamento[Departamento.columns[0:3]]
Poblacion = Poblacion[Poblacion.columns[1:4]]
#Pasamos los datos numéricos a float:
Poblacion = Poblacion.astype({'id_departamento':'float'})
Departamento = Departamento.astype({'id_departamento':'float'})
#%%
## ya habiendo terminado de crear todas nuestras tablas 
## nos guardamos las Tablas Modelo: 
    
Niveles.to_csv(r"Niveles.csv",index=False)
Biblioteca.to_csv(r"Biblioteca.csv",index=False) 
Poblacion.to_csv(r"Poblacion.csv",index=False)
se_cursan.to_csv(r"se_cursan.csv",index=False)
Establecimiento.to_csv(r"Establecimiento.csv",index=False)
Departamento.to_csv(r"Departamento.csv",index=False)
Provincia.to_csv(r"Provincia.csv",index=False)

#-------------------------------------------------------------------
#-------------------------------------------------------------------
#-----------------------FIN LIMPIEZA DE DATOS-----------------------
#-------------------------------------------------------------------
#-------------------------------------------------------------------

#%%
#-------------------------------------------------------------------
#-------------------------------------------------------------------
#-----------------------CONSULTAS SQL------------------------
#-------------------------------------------------------------------
#-------------------------------------------------------------------


"""
i) Para cada departamento informar la provincia, el nombre del departamento,
la cantidad de EE de cada nivel educativo, considerando solamente la
modalidad común, y la cantidad de habitantes por edad según los niveles
educativos. El orden del reporte debe ser alfabético por provincia y dentro de
las provincias, descendente por cantidad de escuelas primarias.
"""
## llamamos EE a establecimientos educativos
consultaSQL = """
    SELECT 
    prov.nombre_provincia AS Provincia,
    d.nombre_depto AS Departamento,
--cantidad de EE con nivel inicial
    (
        SELECT COUNT(*)
        FROM Establecimiento AS e
        JOIN se_cursan AS n ON n.Cueanexo = e.Cueanexo
        WHERE n.Nivel = 'jardin'
          AND e.id_departamento = d.id_departamento
    ) AS Jardines,
-- poblacion por nivel inicial
    (
        SELECT SUM(p.Casos)
        FROM Poblacion AS p
        WHERE p.id_departamento = d.id_departamento
          AND (p.grupo_etario >= 0 AND p.grupo_etario <= 5)
    ) AS Poblacion_Jardin,
    --cantidad de EE con nivel primario

    (
        SELECT COUNT(*)
        FROM Establecimiento AS e
        JOIN se_cursan AS n ON n.Cueanexo = e.Cueanexo
        WHERE n.Nivel = 'primaria'
          AND e.id_departamento = d.id_departamento
    ) AS Primarias,
-- poblacion por nivel primario

    (
        SELECT SUM(p.Casos)
        FROM Poblacion AS p
        WHERE p.id_departamento = d.id_departamento
          AND (p.grupo_etario >= 6 AND p.grupo_etario <= 13)
    ) AS Poblacion_Primaria,
-- poblacion por nivel secundario

    (
        SELECT COUNT(*)
        FROM Establecimiento AS e
        JOIN se_cursan AS n ON n.Cueanexo = e.Cueanexo
        WHERE n.Nivel = 'secundaria'
          AND e.id_departamento = d.id_departamento
    ) AS Secundarios,

-- poblacion por nivel secundario

    (
        SELECT SUM(p.Casos)
        FROM Poblacion AS p
        WHERE p.id_departamento = d.id_departamento
          AND (p.grupo_etario >= 14 AND p.grupo_etario <= 18)
    ) AS Poblacion_Secundaria

FROM Departamento AS d
JOIN Provincia AS prov ON d.id_provincia = prov.id_provincia
-- Joineamos departamento con provincia
ORDER BY Provincia ASC, Primarias DESC
-- lo ordenamos como pide el ejercicio
                  """
uno = dd.sql(consultaSQL).df() 
#%%
"""
ii) Para cada departamento informar la provincia, 
el nombre del departamento y la cantidad de BP fundadas desde 1950. 
El orden del reporte debe ser alfabético por provincia y dentro de las provincias,
descendente por cantidad de BP de dicha capacidad. 
"""


consultaSQL = """
-- tenemos que seleccionar las bibliotecas fundadas despues de 1950 y sino
-- no las sumamos
            SELECT 
                p.nombre_provincia AS Provincia,
                d.nombre_depto AS Departamento,
                SUM(
                    CASE WHEN 
                        b.fecha_fundacion >= '1950-01-01' 
                    THEN 1
                    ELSE 0
                    END
                ) AS Cantidad_BP_fundadas_desde_1950
                
            FROM Departamento AS d
            JOIN Provincia AS p ON d.id_provincia = p.id_provincia
            LEFT OUTER JOIN Biblioteca AS b ON b.id_departamento = d.id_departamento
            GROUP BY 
                p.nombre_provincia, d.nombre_depto
                
            -- Hacemos los Joins pertinentes para que queden todas las bibliotecas 
            --- en los departamentos y provincias     
            ORDER BY 
                p.nombre_provincia ASC, 
                Cantidad_BP_fundadas_desde_1950 DESC 
                
                --ordenamos como pide el ejercicio
            """
dos = dd.sql(consultaSQL).df()

#%%
"""
iii)Para cada departamento, indicar provincia, nombre del departamento, 
cantidad de BP, cantidad de EE (de modalidad común) y población total. 
Ordenar por cantidad EE descendente, cantidad BP descendente, 
nombre de provincia ascendente y nombre de departamento ascendente.
 No omitir casos sin BP o EE. """

consultaSQL = """


        SELECT 
        p.nombre_provincia AS Provincia,
        d.nombre_depto AS Departamento,
        
--contamos la cantidad de EE en cada depto
     (
      SELECT COUNT(*)
      FROM Establecimiento AS e
      WHERE e.id_departamento = d.id_departamento) 
      AS Cantidad_EE,
      
      
--contamos la cantidad de BP en cada depto
    (
     SELECT COUNT(*)
     FROM bibliotecas_populares AS b
     WHERE b.id_departamento = d.id_departamento) 
     AS Cantidad_BP,

--contamos la cantidad de personas en cada depto
    (
     SELECT SUM(pob.Casos)
     FROM Poblacion AS pob
     WHERE pob.id_departamento = d.id_departamento) 
     AS Poblacion_Total

     FROM Departamento AS d
     JOIN Provincia AS p ON d.id_provincia = p.id_provincia
     ORDER BY Cantidad_EE DESC, Cantidad_BP DESC, Provincia ASC, Departamento ASC 
     """
              
tres = dd.sql(consultaSQL).df()
#%% 
"""
iv) Para cada departamento, indicar provincia, el nombre del departamento y
qué dominios de mail se usan más para las BP.
"""
           
consultaSQL = """
    SELECT  
    ANY_VALUE(d.nombre_depto) AS "Departamento", 
    ANY_VALUE(p.nombre_provincia) AS "Provincia", 
    ANY_VALUE(b.mail) AS "Dominio habitual"
    FROM Departamento AS d
    LEFT OUTER JOIN Biblioteca AS b ON b.id_departamento = d.id_departamento
    JOIN Provincia AS p ON d.id_provincia = p.id_provincia
    GROUP BY 
            d.id_departamento, 
    ORDER BY 
            COUNT(b.mail) DESC
            
           """
           
                     
cuatro = dd.sql(consultaSQL).df()   
   
#en esta consulta contamos con el count + el group by mail la cantidad de mails distintos,
#con el order desc ponemos como primer elemento de cada depto el mial que mas se repite 
#y con el distinct nos encargamos de solo tomer ese dato
         
#-------------------------------------------------------------------
#-------------------------------------------------------------------
#-----------------------FIN CONSULTAS SQL---------------------------
#-------------------------------------------------------------------
#-------------------------------------------------------------------

#%%
#GRÁFICO 1:
## agrupamos por provincia y cantidad de bibliotecas populares
bp_por_provincia = tres.groupby("Provincia")["Cantidad_BP"].sum().reset_index()
bp_por_provincia = bp_por_provincia.sort_values(by="Cantidad_BP", ascending=False)

#graficamos:
plt.figure(figsize=(16, 8))
bars =plt.bar(bp_por_provincia["Provincia"], bp_por_provincia["Cantidad_BP"], color="steelblue")
plt.xticks(rotation=85)
plt.figtext(0.5, -0.05, 'Figura 1: Cantidad de Bibliotecas Populares por provincia', wrap=True, 
            horizontalalignment='center', fontsize=14)
plt.xlabel("Provincia")
plt.ylabel("Cantidad de BP")
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2, height + 1, str(int(height)), 
             ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.show()

#%%
#GRÁFICO 2:

def miles(x, pos):
    return f'{int(x):,}'.replace(",", ".")

plt.figure(figsize=(10, 6))

##primero graficamos todos juntos para verlo con distintos colores 
## agarrando los datos de la tabla de la primer consulta sql
plt.scatter(uno["Poblacion_Jardin"], uno["Jardines"], color="green", alpha=0.7, label="Jardín", s = 10)
plt.scatter(uno["Poblacion_Primaria"], uno["Primarias"], color="blue", alpha=0.7, label="Primaria", s = 10)
plt.scatter(uno["Poblacion_Secundaria"], uno["Secundarios"], color="red", alpha=0.7, label="Secundaria", s = 10)

## graficamos todo junto
plt.figtext(0.5, -0.05, 'Figura 2: Cantidad de EE por Población según Nivel Educativo', wrap=True, 
            horizontalalignment='center', fontsize=14)
plt.xlabel("Población por grupo etario")
plt.ylabel("Cantidad de Establecimientos Educativos")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.xlim([0,100000])
plt.ylim([0,250])

plt.gca().xaxis.set_major_formatter(FuncFormatter(miles))
plt.gca().yaxis.set_major_formatter(FuncFormatter(miles))

plt.show()

#%%

plt.figure(figsize=(10, 6))

# graficamos solo con jardin
plt.scatter(uno["Poblacion_Jardin"], uno["Jardines"], color="green", alpha=1, label="Jardín", s = 10)
plt.figtext(0.5, -0.05, 'Figura 2.1: Cantidad de EE por Población según Jardines', wrap=True, 
            horizontalalignment='center', fontsize=14)
plt.xlabel("Población por grupo etario")
plt.ylabel("Cantidad de Jardines")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.xlim([0,100000])
plt.ylim([0,250])

plt.gca().xaxis.set_major_formatter(FuncFormatter(miles))
plt.gca().yaxis.set_major_formatter(FuncFormatter(miles))
plt.show()
#%%

plt.figure(figsize=(10, 6))

# graficamos solo con primaria
plt.scatter(uno["Poblacion_Primaria"], uno["Primarias"], color="blue", alpha=1, label="Primaria", s = 10)


# Estética
plt.figtext(0.5, -0.05, 'Figura 2.2: Cantidad de EE por Población según Primarias', wrap=True, 
            horizontalalignment='center', fontsize=14)
plt.xlabel("Población por grupo etario")
plt.ylabel("Cantidad de Primarias")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.xlim([0,100000])
plt.ylim([0,250])

plt.gca().xaxis.set_major_formatter(FuncFormatter(miles))
plt.gca().yaxis.set_major_formatter(FuncFormatter(miles))

plt.show()
#%%

plt.figure(figsize=(10, 6))

# graficamos solo con secundaria
plt.scatter(uno["Poblacion_Secundaria"], uno["Secundarios"], color="red", alpha=1, label="Secundaria", s = 10)
plt.figtext(0.5, -0.05, 'Figura 2.3: Cantidad de EE por Población según Secundarios', wrap=True, 
            horizontalalignment='center', fontsize=14)

plt.xlabel("Población por grupo etario")
plt.ylabel("Cantidad de Secundarios ")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.xlim([0,100000])
plt.ylim([0,250])

plt.gca().xaxis.set_major_formatter(FuncFormatter(miles))
plt.gca().yaxis.set_major_formatter(FuncFormatter(miles))

plt.show()
#%%
#GRÁFICO 3:
    
#sumamos los tres niveles educativos por fila:
uno['Total'] = uno['Jardines'] + uno['Primarias'] + uno['Secundarios']
#agrupamos por provincia:
ee_por_provincia = uno.groupby('Provincia')['Total'].apply(list)

# Calculamos la mediana de cada provincia
medianas = ee_por_provincia.apply(np.median)

# Ordenamos por mediana
orden = medianas.sort_values().index
datos_ordenados = [ee_por_provincia[prov] for prov in orden]
#preparamos los datos para el boxplot:
labels_ordenados = list(orden)

#graficamos:
fig, ax = plt.subplots(figsize=(12, 6)) #aumentamos el tamaño para muchas provincias
ax.boxplot(datos_ordenados, showmeans=True)
plt.figtext(0.5, -0.05, 'Figura 3: Cantidad de Establecimientos Educativos por Provincia', wrap=True, 
            horizontalalignment='center', fontsize=14)
ax.set_ylabel('Cantidad de EE')
ax.set_xticks(range(1, len(labels_ordenados) + 1))
ax.set_xticklabels(labels_ordenados, rotation=90)

# Aplicamos separador de miles al eje Y
ax.yaxis.set_major_formatter(FuncFormatter(miles))

plt.tight_layout()
plt.show()

uno = uno[uno.columns[0:8]]

#%%
#GRÁFICO 4:
"""Relación entre la cantidad de BP cada mil habitantes y de EE cada mil
habitantes por departamento."""

aux = tres
#generamos este aux para no cambiar los datos originales
aux["EE_nomr"] = tres["Cantidad_EE"]
aux["BP_nomr"] = tres["Cantidad_BP"]

#dividimos por la poblacion y multiplicamos x mil
for i in range(0,len(aux["EE_nomr"])):
    aux["EE_nomr"].iloc[i] = tres["Cantidad_EE"].iloc[i] / (tres["Poblacion_Total"].iloc[i]/1000)   
for i in range(0,len(aux["BP_nomr"])):
    aux["BP_nomr"].iloc[i] = tres["Cantidad_BP"].iloc[i] / (tres["Poblacion_Total"].iloc[i]/1000)


#ploteamos 
plt.scatter(aux["EE_nomr"], aux["BP_nomr"], color="green", alpha=0.6, s = 15)
plt.figtext(0.5, -0.05, 'Figura 4: EE vs BP cada mil habitantes por departamento', wrap=True, 
            horizontalalignment='center', fontsize=10)
plt.xlabel("EE por cada mil habitantes")
plt.ylabel("BP por cada mil habitantes")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.xlim([0,7])
plt.ylim([0,0.8])

plt.show()
