%ACS 341 35% Assignment

%% Task 4 Overfitting and Underfitting

clear; close all; clc;

%% preparing dataset
%load fisheriris
%species_num = grp2idx(species);


%Reading data
cleanedmachinefailure_release = readtable('cleaned machine failure_release.xlsx');% Cutting forces filename reading data
save cleanedmachinefailure_release.mat cleanedmachinefailure_release
load ('cleanedmachinefailure_release.mat')

% Selecting collumns (Feature selection)
%torque =cleanedmachinefailure_release(3:end,5);
%RotSpeed =cleanedmachinefailure_release(3:end,4);

[P_summary, Features, Classes, data_size] = data_statistics(cleanedmachinefailure_release);

%plot Rotational speed against Torque
y =cleanedmachinefailure_release.Torque_Nm_(3:end); %choose the feature you want to plot individually
X =cleanedmachinefailure_release.RotationalSpeed_rpm_(3:end);
y=str2double(y);
X=str2double(X);
figure
scatter(X,y)
title('Rotational speed against Torque')
xlabel('Rotational Speed (rpm)')
ylabel('Torque (Nm)')
%% Training data 

%Create the dataset and set the percentage of data you want to use for
%validation
full_data_set = [X,y];
test_data_percentage = 0.2;
no_data_points=data_size(:,1);
validation_data_percentage=0.8;

[train_data, test_data,train_indices,test_indices] = split_train_test(full_data_set,test_data_percentage); 

%Use this section to set up a k-folds or leave out validation strategy
Number_of_folds = no_data_points * validation_data_percentage;  %Use this
%for k-folds or leave out validation
[train_indices,validation_indices] = crossvalind('LeaveMOut',no_data_points,Number_of_folds); %Returns only indices which you now have to use
%train_data = full_data_set(train_indices, 1:end);
%test_data = full_data_set(test_indices, 1:end);


for m = 1:length(train_data)
    %Let us train a linear regression model first
    degree_of_polynomial = 2;  %Change this variable to decide what type of model to create. 
    % The value of 1 is a linear regression model and 2 and above polynomial model
    model_coefficients = polyfit(train_data(1:m,1), train_data(1:m,2),degree_of_polynomial);   %Change this line to 
    
    %Let us use the model coefficients to predict new values 
    %using the training dataset
    y_prediction_training = polyval(model_coefficients,train_data(1:m,1));
    
    %Let us use the model coefficients to predict new values 
    %using the test/validation dataset
    y_prediction_test = polyval(model_coefficients,test_data(:,1)); 
    
    training_errors = (y_prediction_training - train_data(1:m,2));
    training_rmse(m) = sqrt(mean((training_errors).^2)); %append results to end of training rmse array
    
    %Let us calculate both the validation and training errors and rmse
    test_errors = (y_prediction_test - test_data(:,2));
    test_rmse(m) = sqrt(mean((test_errors).^2)); %append results to end of validation rmse array
end


hold on
plot(test_data(:,1), y_prediction_test, 'o')
legend('data set','predictions')

figure
plot(1:length(training_rmse), training_rmse, 'r')
hold on
plot(1:length(test_rmse), test_rmse, 'b')
xlabel('Training set size');
ylabel('RMSE');
legend('training rmse','test rmse')

%% SVM  Task 8
%Reading data
clc
clear
MachineFailuireSVM = readtable('cleaned machine failure_release_0&1.xlsx');% Cutting forces filename reading data
save MachineFailuireSVM.mat MachineFailuireSVM
load ('MachineFailuireSVM.mat')

% Selecting collumns (Just commenet out when needed)
MachineFailuireSVM=table2array(MachineFailuireSVM(3:end,2:7));%Selected data
MachineFailuireSVM=str2double(MachineFailuireSVM);
Failiure =MachineFailuireSVM(:,6);

%{ 
Torque =str2double(cleanedmachinefailure_release.Torque_Nm_(3:end)); %choose the feature you want to plot individually
RotSpeed =str2double(cleanedmachinefailure_release.RotationalSpeed_rpm_(3:end));
AirTemp=str2double(cleanedmachinefailure_release.AirTemperature_K_(3:end));
ProssTemp=str2double(cleanedmachinefailure_release.ProcessTemperature_K_(3:end));
ToolWear=str2double(cleanedmachinefailure_release.ToolWear_min_(3:end));
MachineFailure=grp2idx(cleanedmachinefailure_release.MachineFailure(3:end));
%}

%% Train Data

%80:20 ratio
failsize=length(Failiure);
y = Failiure(1:end);

rand_num = randperm(failsize);
X_train = MachineFailuireSVM(rand_num(1:(failsize*0.8)),:);
y_train = y(rand_num(1:round(0.8*length(rand_num))),:);

X_test = MachineFailuireSVM(rand_num((failsize*0.8):end),:);
y_test = y(rand_num(round(0.8*length(rand_num))+1:end),:);
% CV partition
c = cvpartition(y_train,'k',5);

% feature selection
opts = statset('display','iter');
classf = @(train_data, train_labels, test_data, test_labels)...
    sum(predict(fitcsvm(train_data, train_labels,'KernelFunction','rbf'), test_data) ~= test_labels);

[fs, history] = sequentialfs(classf, X_train, y_train, 'cv', c, 'options', opts,'nfeatures',2);

%% Best hyperparameter
X_train_w_best_feature = X_train(:,fs);

Md1 = fitcsvm(X_train_w_best_feature,y_train,'KernelFunction','rbf','OptimizeHyperparameters','auto',...
      'HyperparameterOptimizationOptions',struct('AcquisitionFunctionName',...
      'expected-improvement-plus','ShowPlots',true)); % Bayes' Optimization ??.


%% Final test with test set
X_test_w_best_feature = X_test(:,fs);
test_accuracy_for_iter = sum((predict(Md1,X_test_w_best_feature) == y_test))/length(y_test)*100

%% hyperplane ??
figure;
hgscatter = gscatter(X_train_w_best_feature(:,1),X_train_w_best_feature(:,2),y_train);
hold on;
h_sv=plot(Md1.SupportVectors(:,1),Md1.SupportVectors(:,2),'ko','markersize',8);


% test set? data? ?? ??? ????.

gscatter(X_test_w_best_feature(:,1),X_test_w_best_feature(:,2),y_test,'rb','xx')

% decision plane
XLIMs = get(gca,'xlim');
YLIMs = get(gca,'ylim');
[xi,yi] = meshgrid([XLIMs(1):0.01:XLIMs(2)],[YLIMs(1):0.01:YLIMs(2)]);
dd = [xi(:), yi(:)];
pred_mesh = predict(Md1, dd);
redcolor = [1, 0.8, 0.8];
bluecolor = [0.8, 0.8, 1];
pos = find(pred_mesh == 1);
h1 = plot(dd(pos,1), dd(pos,2),'s','color',redcolor,'Markersize',5,'MarkerEdgeColor',redcolor,'MarkerFaceColor',redcolor);
pos = find(pred_mesh == 2);
h2 = plot(dd(pos,1), dd(pos,2),'s','color',bluecolor,'Markersize',5,'MarkerEdgeColor',bluecolor,'MarkerFaceColor',bluecolor);
uistack(h1,'bottom');
uistack(h2,'bottom');
legend([hgscatter;h_sv],{'X','Y','support vectors'})