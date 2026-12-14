%This code is to help you learn about overfitting and underfitting
%You can choose between a hold out validation and cross validation (k-folds
%or leave-out)
%Use the polyfit function to decide the number of degree you want to use. 

%Let us generate some data set
clear all
no_data_points = 300;
X = 6 * rand(no_data_points, 1) - 3;
%y = 4 + 3 * X + randn(no_data_points, 1);    %Try out a linear regression
%dataset
y = (0.5 * X.*X) + X + 2 + rand(no_data_points, 1); %Try out a polynomial regression dataset

%Plot your dataset
figure
plot(X,y, '.')

xlabel('X');
ylabel('y');

%Create the dataset and set the percentage of data you want to use for
%validation
full_data_set = [X,y];
test_data_percentage = 0.2;


[train_data, test_data] = split_train_test(full_data_set,test_data_percentage); 

%Use this section to set up a k-folds or leave out validation strategy
%Number_of_folds = no_data_points * validation_data_percentage;  %Use this
%for k-folds or leave out validation
%[train_indices,validation_indices] = crossvalind('LeaveMOut',no_data_points,Number_of_folds); %Returns only indices which you now have to use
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
