-- create database kyc_verification_logs;
select * from information_schema.columns where table_schema='public';
drop table kyc_verification_logs;
drop table alembic_version;

truncate table kyc_verification_logs;

select * from kyc_verification_logs;

create DATABASE kyc_verification_logs_test;