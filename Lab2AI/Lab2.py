from    sklearn.model_selection import  train_test_split
from    sklearn.preprocessing   import  PolynomialFeatures
from    sklearn.linear_model    import  LinearRegression
from    sklearn.linear_model    import  Ridge
from    sklearn.linear_model    import  Lasso
from    sklearn.linear_model    import  LogisticRegression
from    sklearn.metrics import  mean_squared_error
from    sklearn.metrics import  precision_score
from    sklearn.metrics import  mean_absolute_error
from    sklearn.metrics import  accuracy_score
from    sklearn.metrics import  confusion_matrix
from    sklearn.metrics import  classification_report
from    sklearn.metrics import  r2_score
from    sklearn.metrics import  recall_score
from    sklearn.metrics import  f1_score
import  matplotlib.pyplot   as  plt
import  pandas  as  pd
import  numpy   as  np
import  seaborn as sns
import  joblib

df_gend_sub_processed   =   pd.read_csv("processed_Gend_Sub.csv")
df_test_processed   =   pd.read_csv("processed_Test.csv")
df_train_processed  =   pd.read_csv("processed_Train.csv")



print("\nОбработанные тренировочные данные:")
print(f"Размер: {df_train_processed.shape}")
print(f"Столбцы: {df_train_processed.columns.tolist()}")

print("\nОбработанные тестовые данные:")
print(f"Размер: {df_test_processed.shape}")
print(f"Столбцы: {df_test_processed.columns.tolist()}")

print("\nОбработанные данные для submission:")
print(f"Размер: {df_gend_sub_processed.shape}")
print(f"Столбцы: {df_gend_sub_processed.columns.tolist()}")


numeric_feat    =   df_train_processed.select_dtypes(include=[np.number]).columns.tolist()
print(f"\nЧисловые признаки:{numeric_feat}")

exclude_feat    =   ['PassengerId','Survived','Age']
feat_for_regression =   [col    for col in  numeric_feat    if  col not in  exclude_feat]
feat_for_classification =   [col    for col in  numeric_feat    if  col not in  ['PassengerID','Survived']]

print(f'\nПризнаки для регрессии:{feat_for_regression}')
print(f'\nПризнаки для классификации:{feat_for_classification}')

#Зад 1
print('\n'  +   '='   *   90)
print('Задание 1:\t')
print('='   *   90)

x_reg   =   df_train_processed[feat_for_regression]
y_reg   =   df_train_processed['Age']

x_train_reg,x_test_reg,y_train_reg,y_test_reg   =   train_test_split(
    x_reg, y_reg,  test_size=0.4,  random_state=42
    )

print(f'\nРегрессия - размеры выборок:')
print(f'\nОбучающая:{x_train_reg.shape},\tТестовая:{x_test_reg.shape}')

x_clf   =   df_train_processed[feat_for_classification]
y_clf   =   df_train_processed['Survived']

x_train_clf, x_test_clf, y_train_clf, y_test_clf = train_test_split(
    x_clf, y_clf, test_size=0.3, random_state=42, stratify=y_clf
)

print(f"\nКлассификация - Размеры выборок:")
print(f"Обучающая: {x_train_clf.shape}, Тестовая: {x_test_clf.shape}")

#Зад 2

print('\n'  +   '='   *   90)
print('Задание 2-3:\t')
print('='   *   90)

def evaluate_regression(model,  x_train,    x_test, y_train,    y_test, model_name):
    model.fit(x_train,y_train)

    y_pred_train    =   model.predict(x_train)
    y_pred_test    =   model.predict(x_test)
    
    mse_train   =   mean_squared_error(y_train,y_pred_train)
    mse_test   =   mean_squared_error(y_test,y_pred_test)
    mae_train   =   mean_absolute_error(y_train,y_pred_train)
    mae_test   =   mean_absolute_error(y_test,y_pred_test)
    r2_train    =   r2_score(y_train,y_pred_train)
    r2_test    =   r2_score(y_test,y_pred_test)
    
    print(f"\n{model_name}:")
    print(f"MSE -   Train:  {mse_train:.4f},    Test:   {mse_test:.4f}")
    print(f"MAE -   Train:  {mae_train:.4f},    Test:   {mae_test:.4f}")
    print(f"R²  -   Train:  {r2_train:.4f},     Test:   {r2_test:.4f}")

    return  {
        'model':model,
        'y_pred_train':y_pred_train,
        'y_pred_test':y_pred_test,
        'metrics':{
            'mse_train':mse_train,'mse_test':mse_test,
            'mae_train':mae_train,'mae_test':mae_test,
            'r2_train':r2_train,'r2_test':r2_test
        }
    }

print('\nЛинейная регрессия:\n')
linear_reg  =   LinearRegression()
linear_res  =   evaluate_regression(linear_reg,x_train_reg,x_test_reg,y_train_reg,y_test_reg,"Линейная регрессия")

print('\nПолиномиальная регрессия:\n')
poly    =   PolynomialFeatures(degree=2,include_bias=False)
x_train_poly    =   poly.fit_transform(x_train_reg)
x_test_poly     =   poly.fit_transform(x_test_reg)

poly_reg    =   LinearRegression()
poly_res    =   evaluate_regression(poly_reg,x_train_poly,x_test_poly,y_train_reg,y_test_reg,"Полиномиальная регрессия(degree=2)")

print('\nРегуляционные модели:\n')

ridge_reg   =   Ridge(alpha=1.0)
ridge_res   =   evaluate_regression(ridge_reg,x_train_reg,x_test_reg,y_train_reg,y_test_reg,"Ridge регрессия(L2)")

lasso_reg   =   Lasso(alpha=0.1)
lasso_res   =   evaluate_regression(lasso_reg,x_train_reg,x_test_reg,y_train_reg,y_test_reg,"Lasso регрессия(L1)")

def plot_regression_results(y_true,y_pred,title):
    plt.figure(figsize=(15,5))

    plt.subplot(1,3,1)
    plt.scatter(y_true,y_pred,alpha=0.5)
    plt.plot([y_true.min(),y_true.max()],[y_true.min(),y_true.max()],'r--',lw=2)
    plt.xlabel('Фактические значения')
    plt.ylabel('Предсказанные значения')
    plt.title(f'{title}\nПредсказания vs Фактические')

    plt.subplot(1,3,2)
    residuals   =   y_true  -   y_pred
    plt.scatter(y_pred, residuals,  alpha=0.5)
    plt.axhline(y=0, color='r',  linestyle='--')
    plt.xlabel('Предсказанные значения')
    plt.ylabel('Остатки')
    plt.title('Остатки регрессии')

    plt.subplot(1,3,3)
    plt.hist(residuals, bins=30,    alpha=0.7,  edgecolor='black')
    plt.xlabel('Ошибка')
    plt.ylabel('Частота')
    plt.title('Распределение ошибок')

    plt.tight_layout
    plt.show()

    
plot_regression_results(y_test_reg,linear_res['y_pred_test'],"Линейная регрессия")

print('\n'  +   '='   *   90)
print('Задание 4-5:\t')
print('='   *   90)

def evalute_classification(model,x_train,x_test,y_train,y_test,model_name):
    model.fit(x_train,y_train)

    y_pred_train    =   model.predict(x_train)
    y_pred_test     =   model.predict(x_test)

    if hasattr(model,   'predict_proba'):
        y_pred_proba    =   model.predict_proba(x_test)[:,  1]
    else:
        y_pred_proba    =   None
    
    accurancy_train =   accuracy_score(y_train,y_pred_train)
    accurancy_test  =   accuracy_score(y_test,y_pred_test)
    precision_test  =   precision_score(y_train,y_pred_train)
    recall_test     =   recall_score(y_test,y_pred_test)
    f1_test         =   f1_score(y_test,y_pred_test)

    print(f'\n{model_name}:')
    print(f'Accurancy - Train: {accurancy_train:.4f},\tTest: {accurancy_test:.4f}')
    print(f'Precision: {precision_test:.4f}')
    print(f'Recall: {recall_test:.4f}')
    print(f'F1-Score: {f1_test:.4f}')

    cm  =   confusion_matrix(y_test,y_pred_test)

    return  {
        'model':model,
        'y_pred_train':y_pred_train,
        'y_pred_test':y_pred_test,
        'y_pred_proba':y_pred_proba,
        'metrics':{
            'accurancy_train':accurancy_train,
            'accurancy_test':accurancy_test,
            'precision':precision_test,
            'recall':recall_test,
            'f1':f1_test
        },
        'confusion_matrix':cm
    }

def plot_classification_results(results,model_name,x_train):
    cm =   results['confusion_matrix']

    plt.figure(figsize=(15,5))

    #график 1 Матрица ошибок

    plt.subplot(1,3,1)
    sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',
                xticklabels=['Не выжил','выжил'],
                yticklabels=['Не выжил','выжил'])
    plt.xlabel('Предсказанный класс')
    plt.ylabel('Истинный класс')
    plt.title(f'{model_name}\nМатрица ошибок')

    #График 2 Важность признаков
    plt.subplot(1,3,2)
    if  hasattr(results['model'],'coef_'):
        if  len(results['model'].coef_.shape)   >   1:
            coefficients    =   results['model'].coef_[0]
        else:
            coefficients    =   results['model'].coef_

        feat_importance     =   pd.DataFrame({
            'feature':x_train.columns,
            'importance':abs(coefficients)
        }).sort_values('importance',ascending=True).tail(10)

        plt.barh(feat_importance['feature'],    feat_importance['importance'])
        plt.xlabel('Важность признака')
        plt.title('10 важных признаков')

        #график 3

    plt.subplot(1,3,3)
    if results['y_pred_proba']  is  not None:
        from    sklearn.metrics import  roc_curve,  auc
        fpr,    tpr,    _   =   roc_curve(y_test_clf,   results['y_pred_proba'])
        roc_auc =   auc(fpr,    tpr)

        plt.plot(fpr,   tpr,    color='darkorange',  lw=2,   label=f'ROC curve (AUC = {roc_auc:.2f})')
        plt.plot([0,1], [0,1],  color='navy',       lw=2,   linestyle='--')
        plt.xlim([0.0,  1.0])
        plt.ylim([0.0,  1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC кривая')
        plt.legend(loc="lower right")
    else:
        plt.text(0.5,   0.5,    'ROC кривая недоступна\n(модель не возвращает вероятности)',
                 ha='center',   va='center',    transform=plt.gca().transAxes)
        plt.title('ROC кривая')
    
    plt.tight_layout()
    plt.show()

    return  roc_auc if  results['y_pred_proba'] is  not None    else    None

#4.1
print('\n'  +   '='   *   90)
print('\nБазовая логистическая регрессия:\n')
print('='   *   90)
log_reg =   LogisticRegression(random_state=42, max_iter=1000)
log_results =   evalute_classification(log_reg, x_train_clf,x_test_clf, y_train_clf,y_test_clf,
                                   'Логистическая регрессия')

#4.2
print('\n'  +   '='   *   90)
print('Логистическая регрессия с регуляцией')
print('='   *   90)
log_reg_l2  =   LogisticRegression(penalty='l2',C=0.1,random_state=42,max_iter=1000)
log_l2_results  =   evalute_classification(log_reg_l2,x_train_clf,x_test_clf,y_train_clf,y_test_clf,
                                       'Логистическая регрессия (L2)')
print('\nВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ КЛАССИФИКАЦИИ:')
roc_auc = plot_classification_results(log_results, "Логистическая регрессия", x_train_clf)

print("\n" + "=" * 60)
print("ДЕТАЛЬНЫЙ ОТЧЕТ ПО КЛАССИФИКАЦИИ")
print("=" * 60)
print(classification_report(y_test_clf, log_results['y_pred_test'], 
                          target_names=['Не выжил', 'Выжил']))


#Предсказания на тестовом наборе данных

print('\n'  +   '='   *   90)
print('Предсказание на тестовом наборе')
print('='   *   90)

x_test_final    =   df_test_processed[feat_for_classification]

final_predictions   =   log_results['model'].predict(x_test_final)

survival_predictions    =   pd.DataFrame({
    'PassengerId':  df_test_processed['PassengerId'],
    'Survived':     final_predictions
})

print(f'Предсказания для {len(survival_predictions)} пассажиров из тестового набора:')
print(survival_predictions.head(10))

survival_rate   =   survival_predictions['Survived'].mean()
print(f'\nПроцент выживших в предсказаниях:{survival_rate:.2%}')

survival_predictions.to_csv('lab2_titanic_predictions.csv',index=False)

joblib.dump(linear_res['model'],'lab2_linear_regression_model.pkl')
joblib.dump(log_results['model'],'lab2_logistic_regression_model.pkl')

print("\n"  +   "=" *   60)
print("ЧИНАЗЕС")
print("="   *   60)
print("РЕЗУЛЬТАТЫ СОХРАНЕНЫ")
print("="   *   60)
print("lab2_titanic_predictions.csv - предсказания выживаемости для тестового набора")
print("lab2_linear_regression_model.pkl - модель линейной регрессии (предсказание Age)")
print("lab2_logistic_regression_model.pkl - модель логистической регрессии (предсказание Survived)")