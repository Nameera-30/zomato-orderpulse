# Missing and wrong items

## ITEM-1.1  Missing item
For a missing item, the credit equals the price of the item, capped at ₹150.
max_credit_inr: 150

## ITEM-1.2  Wrong order delivered
If the wrong order was delivered, the credit is up to 50% of the order value, capped at ₹150.
max_credit_inr: 150

## ITEM-1.3  Mostly missing order
When most of the order is missing, treat it as a wrong order under ITEM-1.2 and check the rider timeline first.
