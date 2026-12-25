from pathlib import Path
import pandas as pd
import streamlit as st
from predict import load_model, predict

st.set_page_config(page_title='Hotel booking forecast', page_icon='🏨')
st.caption('HOTEL BOOKINGS   /   ANN DEMO')
st.title('Will this booking be canceled?')
st.write('Enter one reservation to estimate its cancellation score.')

model, saved = load_model(Path(__file__).with_name('hotel_final.pt'))
categories = saved['categories']

def choice(label, col, default):
    options = categories[col]
    return st.selectbox(label, options, index=options.index(default) if default in options else 0)

with st.form('booking'):
    st.subheader('Stay details')
    a, b = st.columns(2)
    with a:
        hotel = choice('Hotel', 'hotel', 'City Hotel')
        lead = st.number_input('Days booked in advance', 0, value=45)
        week = st.number_input('Weekday nights', 0, value=3)
        weekend = st.number_input('Weekend nights', 0, value=1)
        rate = st.number_input('Average daily rate', 0.0, value=110.0)
    with b:
        room = choice('Reserved room', 'reserved_room_type', 'A')
        meal = choice('Meal plan', 'meal', 'BB')
        adults = st.number_input('Adults', 1, value=2)
        children = st.number_input('Children', 0, value=0)
        babies = st.number_input('Babies', 0, value=0)
    st.subheader('Booking details')
    a, b = st.columns(2)
    with a:
        segment = choice('Market segment', 'market_segment', 'Online TA')
        channel = choice('Distribution channel', 'distribution_channel', 'TA/TO')
        customer = choice('Customer type', 'customer_type', 'Transient')
        deposit = choice('Deposit type', 'deposit_type', 'No Deposit')
        country = st.text_input('Country code', 'PRT', max_chars=3).strip().upper()
        agent = st.number_input('Agent ID (0 if none)', 0, value=9)
    with b:
        requests = st.number_input('Special requests', 0, value=1)
        parking = st.number_input('Parking spaces', 0, value=0)
        canceled = st.number_input('Previous cancellations', 0, value=0)
        kept = st.number_input('Previous completed bookings', 0, value=0)
        repeated = st.checkbox('Returning guest')
    submit = st.form_submit_button('Predict cancellation', type='primary')

if submit:
    if week + weekend == 0:
        st.error('Enter at least one night.')
        st.stop()
    booking = dict(hotel=hotel, country=country, agent=agent, distribution_channel=channel,
                   stays_in_weekend_nights=weekend, stays_in_week_nights=week, children=children,
                   adults=adults, babies=babies, lead_time=lead, meal=meal, market_segment=segment,
                   is_repeated_guest=int(repeated), previous_cancellations=canceled,
                   previous_bookings_not_canceled=kept, reserved_room_type=room, deposit_type=deposit,
                   customer_type=customer, adr=rate, required_car_parking_spaces=parking,
                   total_of_special_requests=requests)
    score = float(predict(pd.DataFrame([booking]), model, saved)[0])
    cutoff = saved['threshold']
    st.metric('Cancellation score', f'{score:.1%}')
    st.progress(score)
    st.subheader('Cancellation warning' if score >= cutoff else 'Likely to keep booking')
    st.caption(f'The model flags bookings at {cutoff:.0%} or higher.')
st.caption('Course demo based on two hotels. The score is a model estimate and may differ from the actual cancellation rate.')
