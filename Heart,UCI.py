from ucimlrepo import fetch_ucirepo 
heart_disease = fetch_ucirepo(id=45) 
X = heart_disease.data.features 
Y = heart_disease.data.targets #original target range from 0(absent) to 4(severe)
Y = Y.replace({4:3}) #Merge target 3 and 4
Y = Y.replace({2:1}) #Merge target 2 and 1
Y = Y.replace({3:2}) #Replace 3 with 2 for simpler 0,1,2 classes
Y_Binary = Y.replace({2:1}) #Binary classification of heart disease, Y/N classification
Y = Y.values.ravel()
Y_Binary = Y_Binary.values.ravel()
#print(heart_disease.variables) 
#print(X.info())
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from sklearn.metrics import classification_report
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV
from imblearn.pipeline import Pipeline  


def DataSplit_Trinary():
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y,
    test_size = 0.2, stratify = Y, random_state = 12)
    return X_train, X_test, Y_train, Y_test

def DataSplit_Binary():
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y_Binary,
    test_size = 0.2, stratify = Y_Binary, random_state = 12)
    return X_train, X_test, Y_train, Y_test

def ModelForest_Grid():
    X_train, X_test, Y_train, Y_test = DataSplit_Trinary()   
    
    Processing = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),   #Impute on median instead of mean to prevent skewed results from very high or low values
        ('smote', SMOTE(k_neighbors=5, random_state=12)),
        ('Model', RandomForestClassifier(random_state=12, n_jobs = -1))
        ])
    
    GridSearch = {
        'Model__n_estimators':[900, 250, 200],
        'Model__max_features':[None, 8, 6, 5, 4],
        'Model__min_samples_leaf':[4,3,2,1],
        'Model__bootstrap':[True, False]
        }
    
    Albert = GridSearchCV(
        
        Processing,
        GridSearch,
        n_jobs = -1,
        cv = StratifiedKFold(n_splits=5, shuffle=True, 
             random_state=12),                           #Stratified K-Fold ensures all K-Folds have some representation of minority classes
        scoring = 'f1_macro'                             #Scoring on f1_macro to manage class imbalance  
        )
    
    Albert.fit(X_train,Y_train)
    print(Albert.best_params_)
    Y_pred = Albert.predict(X_test)
    print('-------Trinary with GridSearchCV-------')
    print(classification_report(Y_test, Y_pred))
    
    
    X_train, X_test, Y_train, Y_test = DataSplit_Binary()
    Albert.fit(X_train,Y_train)
    print(Albert.best_params_)
    Y_pred = Albert.predict(X_test)
    print('-------Binary with GridSearchCV-------')
    print(classification_report(Y_test, Y_pred))
    
    
    
def ModelForest():
    X_train, X_test, Y_train, Y_test = DataSplit_Trinary()
    Imputer = SimpleImputer(strategy='median')
    X_train = Imputer.fit_transform(X_train)
    X_test = Imputer.transform(X_test)
    smote = SMOTE(k_neighbors=5, random_state=12)  #Run smote and imputer to measure effect of just the grid search
    X_train, Y_train = smote.fit_resample(X_train, Y_train)
    
    AlbertI = RandomForestClassifier(n_estimators=200, random_state=12, n_jobs=-1)
    AlbertI.fit(X_train,Y_train)
    Y_pred = AlbertI.predict(X_test)
    print('-------Trinary without GridSearchCV-------')
    print(classification_report(Y_test, Y_pred))
    
    
    X_train, X_test, Y_train, Y_test = DataSplit_Binary()
    Imputer = SimpleImputer(strategy='median')
    X_train = Imputer.fit_transform(X_train)
    X_test = Imputer.transform(X_test)
    smote = SMOTE(k_neighbors=5, random_state=12)
    X_train, Y_train = smote.fit_resample(X_train, Y_train)
    AlbertI.fit(X_train,Y_train)
    Y_pred = AlbertI.predict(X_test)
    print('-------Binary without GridSearchCV-------')
    print(classification_report(Y_test, Y_pred))
    
    
    
ModelForest_Grid()
ModelForest()
    
# Performance ranking high to low: (1)Binary with GridSearchCV 
#                         (1)Binary without GridSearchCV
#                   (2)Trinary with GridsearchCV
#              (3)Trinary without GridsearchCV

#Binary classification is significantly more accurate, as expected
#GridSearchCV provided better performance for trinary, as expected
#GridSearchCV had no effect for binary however, unexpected
#Since GridSearchCV uses train data to search for ideal parameters,
#This introduces selection bias where the "best parameters"
#May have just gotten lucky with the cross validation folds
#Baseline model may be reaching max possible accuracy for binary classification
#Causing hyperparameter tuning to have minimal effects

    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
