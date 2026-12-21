-- create database kyc_verification_logs;
select * from information_schema.columns where table_schema='public' and table_name='kyc_verification_logs' order by ordinal_position ;
drop table kyc_verification_logs;

truncate table kyc_verification_logs;

select * from kyc_verification_logs;

create DATABASE kyc_verification_logs_test;